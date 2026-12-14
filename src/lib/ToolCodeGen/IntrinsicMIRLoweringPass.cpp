//===-- IntrinsicMIRLoweringPass.cpp --------------------------------------===//
// Copyright @ Northeastern University Computer Architecture Lab
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//
///
/// \file
/// Implements the Intrinsic MIR Lowering Pass.
//===----------------------------------------------------------------------===//
#include "luthier/ToolCodeGen/IntrinsicMIRLoweringPass.h"
#include "luthier/Common/ErrorCheck.h"
#include "luthier/Common/GenericLuthierError.h"
#include "luthier/Intrinsic/IntrinsicProcessor.h"
#include "luthier/Intrinsic/ReadReg.h"
#include "luthier/Intrinsic/WriteReg.h"
#include "luthier/ToolCodeGen/FunctionAnnotations.h"
#include "luthier/ToolCodeGen/IPPredicatedCFG.h"
#include "luthier/ToolCodeGen/IPPredicatedLivenessPass.h"
#include "luthier/ToolCodeGen/InjectedPayloadAndInstPointAnalysis.h"
#include "luthier/ToolCodeGen/InjectedPayloadPreserveLiveRegsPass.h"
#include "luthier/ToolCodeGen/InjectedPayloadSideEffectsAnalysis.h"
#include "luthier/ToolCodeGen/IntrinsicProcessorsAnalysis.h"
#include "luthier/ToolCodeGen/MIRConvenience.h"
#include "luthier/ToolCodeGen/PredicatedMachineBasicBlock.h"
#include "luthier/ToolCodeGen/SVStorageAndLoadLocations.h"
#include "luthier/ToolCodeGen/StateValueArraySpecs.h"
#include "luthier/ToolCodeGen/StateValueArrayStorage.h"
#include <AMDGPU.h>
#include <GCNSubtarget.h>
#include <SIInstrInfo.h>
#include <SIMachineFunctionInfo.h>
#include <SIRegisterInfo.h>
#include <llvm/ADT/MapVector.h>
#include <llvm/ADT/SetVector.h>
#include <llvm/CodeGen/LivePhysRegs.h>
#include <llvm/CodeGen/MachineFunctionAnalysis.h>
#include <llvm/CodeGen/MachineModuleInfo.h>
#include <llvm/CodeGen/MachineSSAUpdater.h>
#include <llvm/CodeGen/TargetInstrInfo.h>
#include <llvm/CodeGen/TargetSubtargetInfo.h>
#include <llvm/Support/FormatVariadic.h>
#include <utility>

namespace luthier {

namespace {

/// Decode the trailing register-operand args of an inline-asm MachineInstr
/// into (Flag, MachineOperand) pairs. AsmString operands and other non-flag
/// metadata operands are ignored.
llvm::SmallVector<
    std::pair<llvm::InlineAsm::Flag, const llvm::MachineOperand *>>
getInlineAsmArgs(const llvm::MachineInstr &MI) {
  llvm::SmallVector<
      std::pair<llvm::InlineAsm::Flag, const llvm::MachineOperand *>>
      Out;
  for (unsigned I = llvm::InlineAsm::MIOp_FirstOperand,
                NumOps = MI.getNumOperands();
       I < NumOps; ++I) {
    const llvm::MachineOperand &MO = MI.getOperand(I);
    if (!MO.isImm())
      continue;
    const llvm::InlineAsm::Flag F(MO.getImm());
    Out.emplace_back(F, &MI.getOperand(I + 1));
    I += F.getNumOperandRegisters();
  }
  return Out;
}

/// Decomposes the physical register \p Reg into the 32-bit channels the
/// read/write reg SSA machinery tracks:
/// - Registers wider than 32 bits are split into their 32-bit sub-registers.
/// - 32-bit and 1-bit registers (e.g. \c SCC ) are their own channel.
/// - Other sub-32-bit registers (e.g. 16-bit halves) are folded into their
///   32-bit super-register when one exists.
/// This matches the channel keys \c readRegMIRProcessor and
/// \c writeRegMIRProcessor expect.
void getRegChannels(llvm::MCRegister Reg, const llvm::SIRegisterInfo &TRI,
                    const llvm::MachineRegisterInfo &MRI,
                    llvm::SmallVectorImpl<llvm::MCRegister> &Channels) {
  const unsigned SizeInBits = TRI.getRegSizeInBits(Reg, MRI);
  if (SizeInBits > 32) {
    for (unsigned I = 0, E = SizeInBits / 32; I < E; ++I)
      Channels.push_back(TRI.getSubReg(
          Reg, llvm::SIRegisterInfo::getSubRegFromChannel(I)));
  } else if (SizeInBits == 32 || SizeInBits == 1) {
    Channels.push_back(Reg);
  } else {
    llvm::MCRegister Super = TRI.get32BitRegister(Reg);
    Channels.push_back(Super ? Super : Reg);
  }
}

/// Computes the registers live-out of the \p PatchPoint on either lane
/// partition, i.e. the set of registers the injected payload must preserve.
/// \return \c false if the liveness of the \p PatchPoint 's block is not
/// known, \c true otherwise
bool computeLiveOutAtPatchPoint(const llvm::MachineInstr &PatchPoint,
                                const IPPredicatedCFG &CFG,
                                const IPPredicatedLiveness &Liveness,
                                llvm::LivePhysRegs &Live) {
  const llvm::MachineBasicBlock &MBB = *PatchPoint.getParent();
  Live.init(*MBB.getParent()->getSubtarget().getRegisterInfo());
  if (!CFG.contains(MBB))
    return false;
  const PredicatedMachineBasicBlock &PMBB = CFG.at(MBB);
  if (const llvm::LivePhysRegs *LO = Liveness.getPMBBActiveLiveOuts(PMBB))
    for (llvm::MCPhysReg R : *LO)
      Live.addReg(R);
  if (const llvm::LivePhysRegs *LO = Liveness.getPMBBInactiveLiveOuts(PMBB))
    for (llvm::MCPhysReg R : *LO)
      Live.addReg(R);
  // Step backward up to, but not including, the patch point itself.
  for (auto It = MBB.rbegin(), End = MBB.rend();
       It != End && &*It != &PatchPoint; ++It)
    Live.stepBackward(*It);
  return true;
}

} // namespace

bool IntrinsicMIRLoweringPass::lowerIntrinsics(
    llvm::MachineFunction &MF,
    const IntrinsicsProcessorsAnalysis::Result &IntrinsicsProcessors) {
  llvm::LLVMContext &Ctx = MF.getFunction().getContext();
  const auto &ST = MF.getSubtarget<llvm::GCNSubtarget>();
  const llvm::SIInstrInfo *TII = ST.getInstrInfo();
  const llvm::SIRegisterInfo *TRI = ST.getRegisterInfo();
  llvm::MachineRegisterInfo &MRI = MF.getRegInfo();

  bool Changed = false;

  auto VirtRegBuilder = [&](const llvm::MCRegisterClass *RC) {
    return MRI.createVirtualRegister(TRI->getRegClass(RC->getID()));
  };

  for (llvm::MachineBasicBlock &MBB : MF) {
    for (llvm::MachineInstr &MI : llvm::make_early_inc_range(MBB)) {
      if (!MI.isInlineAsm())
        continue;
      llvm::StringRef IntrinsicName(
          MI.getOperand(llvm::InlineAsm::MIOp_AsmString).getSymbolName());

      if (IntrinsicName == "luthier::readReg" ||
          IntrinsicName == "luthier::writeReg") {
        Ctx.emitError(llvm::toString(LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
            "Encountered {0} in machine function {1} outside of an injected "
            "payload's register access lowering; it can only be used inside "
            "injected payloads.",
            IntrinsicName, MF.getName()))));
        return Changed;
      }

      std::optional<IntrinsicProcessor> Processor =
          IntrinsicsProcessors.getProcessorIfRegistered(IntrinsicName);
      /// Not a Luthier intrinsic; leave the inline assembly untouched
      if (!Processor.has_value())
        continue;

      auto MIBuilder = [&](int Opcode) {
        return llvm::BuildMI(MBB, MI, llvm::MIMetadata(MI), TII->get(Opcode));
      };

      if (auto Err = Processor->MIRProcessor(MF, getInlineAsmArgs(MI),
                                             MIBuilder, VirtRegBuilder)) {
        Ctx.emitError(llvm::toString(std::move(Err)));
        return Changed;
      }
      MI.eraseFromParent();
      Changed = true;
    }
  }
  return Changed;
}

bool IntrinsicMIRLoweringPass::processInjectedPayload(
    llvm::MachineFunction &MF,
    const IntrinsicsProcessorsAnalysis::Result &IntrinsicsProcessors,
    const StateValueArraySpecs &SVASpecs, const llvm::MachineInstr &PatchPoint,
    const InstPointSVALoadPlan &LoadPlan,
    const llvm::LivePhysRegs *LiveAtPatchPoint,
    const InjectedPayloadSideEffects &SideEffects) {
  llvm::Function &F = MF.getFunction();
  llvm::LLVMContext &Ctx = F.getContext();
  const auto &ST = MF.getSubtarget<llvm::GCNSubtarget>();
  const llvm::SIInstrInfo *TII = ST.getInstrInfo();
  const llvm::SIRegisterInfo *TRI = ST.getRegisterInfo();
  llvm::MachineRegisterInfo &MRI = MF.getRegInfo();
  auto *SIMFI = MF.getInfo<llvm::SIMachineFunctionInfo>();
  const auto &ArgInfo = SIMFI->getArgInfo();
  const llvm::DebugLoc DL;
  using PV = llvm::AMDGPUFunctionArgInfo::PreloadedValue;

  auto emitError = [&](const std::string &Msg) {
    Ctx.emitError(llvm::toString(LUTHIER_MAKE_GENERIC_ERROR(
        llvm::formatv("IntrinsicMIRLoweringPass: injected payload {0}: {1}",
                      MF.getName(), Msg))));
  };

  const llvm::MCRegister SVAVGPR = LoadPlan.StateValueArrayLoadVGPR;
  if (!SVAVGPR) {
    emitError("the SVA load plan of the payload's instrumentation point has "
              "no SVA load VGPR");
    return false;
  }

  /// How the value of a tracked 32-bit channel enters and leaves the payload
  enum class ChannelKind {
    /// Copied from/to its physical register
    PhysReg,
    /// A channel of the EXEC mask; Copied from/to EXEC as a whole
    Exec,
    /// The app's value lives in an SVA frame spill lane; read/written with
    /// V_READLANE/V_WRITELANE
    FrameLane,
    /// The app's value of the SVA load VGPR, spilled by the SVA load
    /// mechanism into its clobber location
    SVALoadClobber,
    /// The SVA load VGPR, which does not hold any app value
    DeadSVALoadDest
  };

  struct ChannelInfo {
    ChannelKind Kind{ChannelKind::PhysReg};
    const llvm::TargetRegisterClass *RC{nullptr};
    std::unique_ptr<llvm::MachineSSAUpdater> Updater{};
    llvm::Register EntryValue{};
    /// SVA lane of a \c ChannelKind::FrameLane channel
    uint8_t Lane{0};
  };

  /// Every channel whose value is tracked across the payload
  llvm::MapVector<llvm::MCRegister, ChannelInfo> Channels;

  auto addChannel = [&](llvm::MCRegister Ch, ChannelKind Kind,
                        llvm::Register EntryValue, uint8_t Lane = 0) {
    ChannelInfo &CI = Channels[Ch];
    CI.Kind = Kind;
    CI.RC = MRI.getRegClass(EntryValue);
    CI.EntryValue = EntryValue;
    CI.Lane = Lane;
    CI.Updater = std::make_unique<llvm::MachineSSAUpdater>(MF);
    CI.Updater->Initialize(EntryValue);
  };

  /// 1. Splice a fresh entry MBB in front of the payload body, and make it
  /// the payload's new entry point. Everything that reads the application's
  /// registers — the EXEC copy, the preservation of live registers the payload
  /// does not access, the copies of the registers it does access, and the SVA
  /// reads — is emitted into it, before its branch to the old entry block.
  ///
  /// The new block has no predecessors, so its live-in list alone defines the
  /// application's value of every register read in it, and none of those
  /// reads needs a dummy def to dominate it. Reading the app's registers in
  /// any later block instead (e.g. because some other code got spliced in
  /// front of these copies) leaves them with no reaching def, which the
  /// machine verifier rejects as "Using an undefined physical register";
  /// papering over that with an \c IMPLICIT_DEF of the physical register
  /// makes the copy read an undefined value, so the backend is free to drop
  /// it and the payload then reads whatever the virtual register's eventual
  /// physical register happens to hold.
  ///
  /// The new block is also unconditional: a single-block payload gives the
  /// AMDGPU backend's SCC-related optimizations a separate block to work with.
  llvm::MachineBasicBlock &Body = MF.front();
  llvm::MachineBasicBlock *NewEntry =
      MF.CreateMachineBasicBlock(Body.getBasicBlock());
  MF.insert(Body.getIterator(), NewEntry);
  for (const auto &LI : Body.liveins())
    NewEntry->addLiveIn(LI.PhysReg, LI.LaneMask);
  NewEntry->addSuccessor(&Body);
  (void)llvm::BuildMI(*NewEntry, NewEntry->end(), DL,
                      TII->get(llvm::AMDGPU::S_BRANCH))
      .addMBB(&Body);

  llvm::MachineBasicBlock &EntryMBB = *NewEntry;
  if (!EntryMBB.isLiveIn(SVAVGPR))
    EntryMBB.addLiveIn(SVAVGPR);
  /// Insert before the new entry's branch, so instructions land in program
  /// order ahead of it.
  const llvm::MachineBasicBlock::iterator EntryIt =
      EntryMBB.getFirstTerminator();

  /// Last instruction reading the SVA in the entry block; Kills the SVA
  llvm::MachineInstr *LastSVARead = nullptr;
  /// SVA lanes copied into virtual scalar registers that are not modified by
  /// the payload, and must be written back to the SVA before returning
  llvm::SmallVector<std::pair<uint8_t, llvm::Register>, 16> SVALaneVRegs;

  auto readSVALane = [&](uint8_t Lane) -> llvm::Register {
    llvm::Register V =
        MRI.createVirtualRegister(&llvm::AMDGPU::SReg_32_XM0_XEXECRegClass);
    LastSVARead = llvm::BuildMI(EntryMBB, EntryIt, DL,
                                TII->get(llvm::AMDGPU::V_READLANE_B32), V)
                      .addReg(SVAVGPR)
                      .addImm(Lane)
                      .getInstr();
    return V;
  };

  /// Physical registers whose application value is read in the entry block
  /// (preserved registers, accessed registers, the SVA load clobber location).
  /// They stay live-ins of the entry block even when the entry block then
  /// overwrites them, e.g. with a calling-convention argument of the payload.
  llvm::SmallVector<llvm::MCRegister, 32> AppReadRegs;

  /// Drops \p Reg from the entry block's live-ins once the entry block
  /// defines it, unless the app's value of an overlapping register is read
  /// there first.
  auto removeLiveIn = [&](llvm::MCRegister Reg) {
    for (llvm::MCRegister R : TRI->sub_and_superregs_inclusive(Reg)) {
      if (!EntryMBB.isLiveIn(R))
        continue;
      if (llvm::any_of(AppReadRegs, [&](llvm::MCRegister Read) {
            return TRI->regsOverlap(Read, R);
          }))
        continue;
      EntryMBB.removeLiveIn(R);
    }
  };

  /// Hands \p Src to the payload body as its value of the calling-convention
  /// register \p CCReg (a preloaded SGPR argument or the packed work-item ID).
  ///
  /// ISel reads each such register exactly once, with a
  /// <tt>%LiveIn = COPY $CCReg</tt> in the original entry block, which is now
  /// \c Body. Writing \c $CCReg here and letting that copy read it would make
  /// an allocatable physical register live across the edge to \c Body, which
  /// pre-RA SSA MIR does not allow: \c LiveVariables only treats
  /// non-allocatable successor live-ins as live-out, so it marks the write
  /// here dead, and the register allocator is then free to hand \c $CCReg to
  /// anything else across the edge (e.g. the preserved app value of the same
  /// register, which gets spilled and killed before \c Body reads it).
  ///
  /// Instead, the ISel copy is redirected to read \p Src directly, and
  /// \c $CCReg is dropped from \c Body 's live-ins. Only when the body still
  /// reads \c $CCReg some other way is the physical register written here.
  ///
  /// \return \c true if \c $CCReg was written in the entry block
  auto bindCallingConvReg = [&](llvm::MCRegister CCReg,
                                llvm::Register Src) -> bool {
    if (llvm::Register LiveInV = MRI.getLiveInVirtReg(CCReg)) {
      for (llvm::MachineInstr &DefMI :
           llvm::make_early_inc_range(MRI.def_instructions(LiveInV))) {
        if (!DefMI.isCopy() || DefMI.getParent() == &EntryMBB)
          continue;
        llvm::MachineOperand &SrcMO = DefMI.getOperand(1);
        if (SrcMO.getReg() != CCReg || SrcMO.getSubReg())
          continue;
        SrcMO.setReg(Src);
        SrcMO.setIsKill(false);
      }
    }
    const bool ReadOutsideEntry = llvm::any_of(
        TRI->sub_and_superregs_inclusive(CCReg), [&](llvm::MCRegister R) {
          return llvm::any_of(MRI.use_nodbg_instructions(R),
                              [&](const llvm::MachineInstr &UseMI) {
                                return UseMI.getParent() != &EntryMBB;
                              });
        });
    if (ReadOutsideEntry) {
      (void)llvm::BuildMI(EntryMBB, EntryIt, DL, TII->get(llvm::AMDGPU::COPY),
                          CCReg)
          .addReg(Src);
      return true;
    }
    for (llvm::MCRegister R : TRI->sub_and_superregs_inclusive(CCReg))
      if (Body.isLiveIn(R))
        Body.removeLiveIn(R);
    return false;
  };

  /// 2. Before the MBB entry iterator, copy the EXEC mask into the
  /// appropriately sized virtual scalar register; If the payload has asked for
  /// the EXEC mask to be set to one before the injected payload is run (i.e.
  /// the payload has the
  /// \c ExecuteSingleLaneAttribute attribute) then set the execute mask
  /// physical register to one.
  const bool IsWave32 = ST.isWave32();
  const llvm::MCRegister ExecReg =
      IsWave32 ? llvm::AMDGPU::EXEC_LO : llvm::AMDGPU::EXEC;
  if (!EntryMBB.isLiveIn(ExecReg))
    EntryMBB.addLiveIn(ExecReg);
  // The old entry block executes under the EXEC set up here.
  if (!Body.isLiveIn(ExecReg))
    Body.addLiveIn(ExecReg);
  {
    llvm::Register ExecVReg = MRI.createVirtualRegister(
        IsWave32 ? &llvm::AMDGPU::SReg_32_XM0_XEXECRegClass
                 : &llvm::AMDGPU::SReg_64_XEXECRegClass);
    (void)llvm::BuildMI(EntryMBB, EntryIt, DL, TII->get(llvm::AMDGPU::COPY),
                        ExecVReg)
        .addReg(ExecReg);
    if (IsWave32) {
      addChannel(llvm::AMDGPU::EXEC_LO, ChannelKind::Exec, ExecVReg);
    } else {
      // Track the two halves as their own channels so that readReg/writeReg
      // of EXEC_LO / EXEC_HI / EXEC all go through the same SSA values
      for (auto [Ch, SubIdx] :
           {std::pair{llvm::MCRegister(llvm::AMDGPU::EXEC_LO),
                      unsigned(llvm::AMDGPU::sub0)},
            std::pair{llvm::MCRegister(llvm::AMDGPU::EXEC_HI),
                      unsigned(llvm::AMDGPU::sub1)}}) {
        llvm::Register Half = MRI.createVirtualRegister(
            &llvm::AMDGPU::SReg_32_XM0_XEXECRegClass);
        (void)llvm::BuildMI(EntryMBB, EntryIt, DL,
                            TII->get(llvm::AMDGPU::COPY), Half)
            .addReg(ExecVReg, llvm::RegState::NoFlags, SubIdx);
        addChannel(Ch, ChannelKind::Exec, Half);
      }
    }
    if (F.hasFnAttribute(ExecuteSingleLaneAttribute))
      (void)llvm::BuildMI(EntryMBB, EntryIt, DL,
                          TII->get(IsWave32 ? llvm::AMDGPU::S_MOV_B32
                                            : llvm::AMDGPU::S_MOV_B64),
                          ExecReg)
          .addImm(1);
  }

  /// 3. All the registers accessed by the PATCH_POINT
  /// instruction of the payload now have to be initialized for read/writes. All
  /// of them should get iterated over their root register, and have their
  /// SSA updater appropriately initialized. A COPY instruction must be emitted
  /// from the root physical registers to an appropriate class virtual register
  /// in the entry basic block's iterator, and its virtual value must be
  /// registered with the physical register's SSA updater. Note that:
  /// - EXEC mask's read/writes must be done to its virtual register saved
  /// in a previous step.
  /// - For registers clobbering the injected payload's frame registers (PSB,
  /// stack pointer, and frame pointer), a read lane instruction must be emitted
  /// from the SVA's VGPR.
  /// - If SCC has to be accessed, it must be the very last register that gets
  /// processed to esure a free copy SGPR is available for
  /// it. (See InjectedPayloadPreserveLiveRegsPass for more details).
  /// - If the SVA's load mechanism has to spill the SVA destination register,
  /// and the injected payload needs to access it (e.g. SVA gets loaded into
  /// v0, and the payload also wants to read/write v0), the spilled register
  /// must be loaded into a virtual register of its original class.
  ///
  /// At the end of this stage the SVA must be killed.
  llvm::SmallSetVector<llvm::MCRegister, 16> AccessedChannels;
  for (const llvm::MachineOperand &MO : PatchPoint.operands()) {
    if (!MO.isReg() || !MO.getReg().isPhysical())
      continue;
    llvm::SmallVector<llvm::MCRegister, 4> RegChannels;
    getRegChannels(MO.getReg().asMCReg(), *TRI, MRI, RegChannels);
    AccessedChannels.insert(RegChannels.begin(), RegChannels.end());
  }

  // Channels of the payload's frame registers, and the SVA lanes holding the
  // app's values of them while the payload runs
  struct FrameLane {
    llvm::MCRegister Ch;
    uint8_t Lane;
    /// Whether the lane must be preserved regardless of the app's liveness and
    /// the payload's accesses
    bool AlwaysPreserve;
  };
  llvm::SmallVector<FrameLane, 8> FrameLanes;
  // The payload's stack pointer, frame pointer, and instrumentation stack V#
  // (s[0:3]) are always set up by InjectedPayloadPEIPass
  FrameLanes.push_back({SIMFI->getStackPtrOffsetReg(),
                        StateValueArraySpecs::getStackPointerRegSpillLane(),
                        false});
  FrameLanes.push_back({SIMFI->getFrameOffsetReg(),
                        StateValueArraySpecs::getFramePointerRegSpillLane(),
                        false});
  for (unsigned I = 0; I < 4; ++I)
    FrameLanes.push_back(
        {TRI->getSubReg(SIMFI->getScratchRSrcReg(),
                        llvm::SIRegisterInfo::getSubRegFromChannel(I)),
         static_cast<uint8_t>(StateValueArraySpecs::getRsrcBufferSpillLane() +
                              I),
         false});
  // The flat scratch register is always overwritten on targets with absolute
  // flat scratch by InjectedPayloadPEIPass, so the app's value of it is always
  // preserved
  if (std::optional<uint8_t> FSLane = SVASpecs.getScratchSpillLane()) {
    FrameLanes.push_back({llvm::AMDGPU::FLAT_SCR_LO, *FSLane, true});
    FrameLanes.push_back({llvm::AMDGPU::FLAT_SCR_HI,
                          static_cast<uint8_t>(*FSLane + 1), true});
  }
  auto isFrameChannel = [&](llvm::MCRegister Ch) {
    return llvm::any_of(FrameLanes,
                        [&](const FrameLane &FL) { return FL.Ch == Ch; });
  };

  auto seedPhysRegChannel = [&](llvm::MCRegister Ch) -> bool {
    const llvm::TargetRegisterClass *BaseRC = TRI->getPhysRegBaseClass(Ch);
    const llvm::TargetRegisterClass *RC =
        BaseRC ? TRI->getCrossCopyRegClass(BaseRC) : nullptr;
    if (RC)
      RC = TRI->getAllocatableClass(RC);
    if (!RC) {
      emitError(llvm::formatv("physical register {0} has no allocatable "
                              "register class to be copied into",
                              llvm::printReg(Ch, TRI))
                    .str());
      return false;
    }
    if (!EntryMBB.isLiveIn(Ch))
      EntryMBB.addLiveIn(Ch);
    llvm::Register V = MRI.createVirtualRegister(RC);
    AppReadRegs.push_back(Ch);
    (void)llvm::BuildMI(EntryMBB, EntryIt, DL, TII->get(llvm::AMDGPU::COPY), V)
        .addReg(Ch);
    addChannel(Ch, ChannelKind::PhysReg, V);
    return true;
  };


  /// 2.5. Preserve the registers live at the patch point that the payload
  /// does not access. Their application values are copied into virtual
  /// registers here, right after the EXEC mask has been set up, and copied
  /// back in every return block before the EXEC mask is restored, so the
  /// saves and restores run under the same mask. Registers the payload
  /// accesses are carried by the channels set up below instead, as are the
  /// frame registers' SVA lanes and the SVA load VGPR.
  InjectedPayloadPreservedRegs PreservedRegs;
  if (LiveAtPatchPoint) {
    llvm::SmallVector<llvm::MCRegister, 32> NotPreserved(
        AccessedChannels.begin(), AccessedChannels.end());
    for (const FrameLane &FL : FrameLanes)
      NotPreserved.push_back(FL.Ch);
    NotPreserved.push_back(SVAVGPR);
    if (AccessedChannels.contains(SVAVGPR) && LoadPlan.LoadDestClobbersAppVGPR)
      if (const auto *TwoAGPRStorage = llvm::dyn_cast<TwoAGPRValueStorage>(
              &LoadPlan.StateValueStorageLocation))
        NotPreserved.push_back(TwoAGPRStorage->TempAGPR);
    llvm::SmallVector<llvm::MCPhysReg, 16> Preserve =
        computeInjectedPayloadPreservedRegs(MF, PatchPoint, *LiveAtPatchPoint,
                                            SideEffects, NotPreserved);
    PreservedRegs =
        emitInjectedPayloadPreserveSaves(MF, EntryMBB, EntryIt, Preserve);
    for (const auto &P : PreservedRegs.Regs)
      AppReadRegs.push_back(P.PhysReg);
  }

  /// Where the SVA load mechanism spills the app's value of the SVA load VGPR
  llvm::MCRegister SVALoadClobberLocation{};

  for (llvm::MCRegister Ch : AccessedChannels) {
    // EXEC is already tracked; SCC is processed last; Frame channels are
    // processed below
    if (Channels.contains(Ch) || Ch == llvm::AMDGPU::SCC || isFrameChannel(Ch))
      continue;
    if (Ch == SVAVGPR) {
      llvm::Register V =
          MRI.createVirtualRegister(&llvm::AMDGPU::VGPR_32RegClass);
      if (LoadPlan.LoadDestClobbersAppVGPR) {
        const auto *TwoAGPRStorage = llvm::dyn_cast<TwoAGPRValueStorage>(
            &LoadPlan.StateValueStorageLocation);
        if (!TwoAGPRStorage) {
          emitError("the SVA load VGPR clobbers an app VGPR, but the SVA "
                    "storage does not provide a spill location for it");
          return true;
        }
        SVALoadClobberLocation = TwoAGPRStorage->TempAGPR;
        if (!EntryMBB.isLiveIn(SVALoadClobberLocation))
          EntryMBB.addLiveIn(SVALoadClobberLocation);
        AppReadRegs.push_back(SVALoadClobberLocation);
        (void)llvm::BuildMI(EntryMBB, EntryIt, DL,
                            TII->get(llvm::AMDGPU::COPY), V)
            .addReg(SVALoadClobberLocation);
        addChannel(Ch, ChannelKind::SVALoadClobber, V);
      } else {
        // The app does not hold a value in the SVA load VGPR
        (void)llvm::BuildMI(EntryMBB, EntryIt, DL,
                            TII->get(llvm::AMDGPU::IMPLICIT_DEF), V);
        addChannel(Ch, ChannelKind::DeadSVALoadDest, V);
      }
      continue;
    }
    if (!seedPhysRegChannel(Ch))
      return true;
  }

  // Frame registers' spill lanes are read if the payload accesses them, or if
  // the app's value in them must be preserved across the payload
  for (const FrameLane &FL : FrameLanes) {
    const bool MustPreserve = FL.AlwaysPreserve || !LiveAtPatchPoint ||
                              LiveAtPatchPoint->contains(FL.Ch);
    if (!AccessedChannels.contains(FL.Ch) && !MustPreserve)
      continue;
    addChannel(FL.Ch, ChannelKind::FrameLane, readSVALane(FL.Lane), FL.Lane);
  }

  /// 4. Before the entry MBB iterator, for every SVA arg present in the SVA's
  /// specification:
  ///   - If the payload asks for it via the absence of the associated
  ///   `amdgpu-no-*` attributes, load it into the place expected by
  ///   the calling convention from its lane(s) inside the SVA.
  ///   - Also copy the individual lanes of each SVA into virtual scalar
  ///   registers, regardless of it being asked by the injected payload's
  ///   calling convention.
  /// - Keep track of the virtual scalar registers associated with each SVA;
  /// We will have to restore them into individual lanes of the SVA at the
  /// very end.
  bool Failed = false;
  forEachScalarValueArgument([&](auto SAConstant) {
    constexpr ScalarValueArgument SA = std::decay_t<decltype(SAConstant)>::value;
    using Info = ScalarValueArgumentInfo<SA>;
    if (Failed)
      return;
    auto LaneIt = SVASpecs.findArgumentLane(SA);
    if (LaneIt == SVASpecs.argument_lane_end())
      return;
    const uint8_t LaneBase = LaneIt->second;

    llvm::SmallVector<llvm::Register, 2> LaneVRegs;
    for (uint8_t I = 0; I < Info::NumLanes; ++I) {
      llvm::Register V = readSVALane(LaneBase + I);
      SVALaneVRegs.emplace_back(LaneBase + I, V);
      LaneVRegs.push_back(V);
    }

    if (F.hasFnAttribute(Info::NoAttrName))
      return;

    const llvm::ArgDescriptor *Desc =
        std::get<0>(ArgInfo.getPreloadedValue(Info::PreloadEnumVal));
    if (!Desc || !Desc->isRegister()) {
      emitError(llvm::formatv("payload uses scalar value argument {0}, but "
                              "its calling convention does not assign it a "
                              "register",
                              static_cast<int>(SA))
                    .str());
      Failed = true;
      return;
    }
    llvm::MCRegister CCReg = Desc->getRegister();
    llvm::SmallVector<llvm::MCRegister, 2> CCChannels;
    getRegChannels(CCReg, *TRI, MRI, CCChannels);
    if (CCChannels.size() != Info::NumLanes) {
      emitError(llvm::formatv("calling convention register {0} of scalar "
                              "value argument {1} does not have {2} channels",
                              llvm::printReg(CCReg, TRI), static_cast<int>(SA),
                              Info::NumLanes)
                    .str());
      Failed = true;
      return;
    }
    bool WroteCCReg = false;
    if (Info::NumLanes == 1) {
      WroteCCReg = bindCallingConvReg(CCChannels[0], LaneVRegs[0]);
    } else {
      // Build the pair in a plain allocatable SGPR class rather than the
      // calling-convention register's minimal class (e.g. CCR_SGPR_64, only
      // s[0:1]..s[28:29]): its lanes stay live until they are written back to
      // the SVA in every return block, and must not be confined to a handful
      // of registers the application's restored values can fully occupy.
      const llvm::TargetRegisterClass *PairRC =
          llvm::SIRegisterInfo::getSGPRClassForBitWidth(
              TRI->getRegSizeInBits(CCReg, MRI));
      llvm::Register Pair = MRI.createVirtualRegister(PairRC);
      auto MIB = llvm::BuildMI(EntryMBB, EntryIt, DL,
                                TII->get(llvm::AMDGPU::REG_SEQUENCE), Pair);
      for (uint8_t I = 0; I < Info::NumLanes; ++I) {
        unsigned SubIdx = TRI->getSubRegIndex(CCReg, CCChannels[I]);
        (void)MIB.addReg(LaneVRegs[I]).addImm(SubIdx);
      }
      WroteCCReg = bindCallingConvReg(CCReg, Pair);
    }
    if (WroteCCReg)
      removeLiveIn(CCReg);
  });
  if (Failed)
    return true;

  /// 5. If the payload requires any of the threadIdx.* values (i.e.
  /// any of the `amdgpu-no-threadIdx.*` is absent from the payload attribute
  /// list) then the packed workitem value must be loaded from sp-4 offset of
  /// the instrumentation stack before the MBB entry iterator; Otherwise, the
  /// value should not loaded.
  llvm::MCRegister WorkItemIDReg{};
  {
    static constexpr std::pair<PV, llvm::StringLiteral> WorkItemIDs[] = {
        {PV::WORKITEM_ID_X, "amdgpu-no-workitem-id-x"},
        {PV::WORKITEM_ID_Y, "amdgpu-no-workitem-id-y"},
        {PV::WORKITEM_ID_Z, "amdgpu-no-workitem-id-z"}};
    for (const auto &[WorkItemPV, NoAttr] : WorkItemIDs) {
      if (F.hasFnAttribute(NoAttr))
        continue;
      const llvm::ArgDescriptor *Desc =
          std::get<0>(ArgInfo.getPreloadedValue(WorkItemPV));
      if (!Desc || !Desc->isRegister()) {
        emitError("payload uses the work-item ID, but its calling convention "
                  "does not assign it a register");
        return true;
      }
      if (WorkItemIDReg && WorkItemIDReg != Desc->getRegister()) {
        emitError("payload's calling convention expects unpacked work-item "
                  "IDs; Only the packed work-item ID is supported");
        return true;
      }
      WorkItemIDReg = Desc->getRegister();
    }
    if (WorkItemIDReg) {
      // Assemble the instrumentation stack V# from its SVA lanes. The store
      // lanes are not affected by the payload since the stack pointer points
      // above them, so they are not written back on return.
      llvm::Register RsrcLanes[4];
      for (unsigned I = 0; I < 4; ++I) {
        const uint8_t Lane = StateValueArraySpecs::getBufferRsrcStoreLane() + I;
        RsrcLanes[I] = readSVALane(Lane);
      }
      llvm::Register Rsrc =
          MRI.createVirtualRegister(&llvm::AMDGPU::SGPR_128RegClass);
      auto RS = llvm::BuildMI(EntryMBB, EntryIt, DL,
                              TII->get(llvm::AMDGPU::REG_SEQUENCE), Rsrc);
      for (unsigned I = 0; I < 4; ++I)
        (void)RS.addReg(RsrcLanes[I])
            .addImm(llvm::SIRegisterInfo::getSubRegFromChannel(I));
      llvm::Register WorkItemIDV =
          MRI.createVirtualRegister(&llvm::AMDGPU::VGPR_32RegClass);
      // vdata, srsrc, soffset, offset, cpol, swz
      (void)llvm::BuildMI(EntryMBB, EntryIt, DL,
                          TII->get(llvm::AMDGPU::BUFFER_LOAD_DWORD_OFFSET),
                          WorkItemIDV)
          .addReg(Rsrc)
          .addImm(-4)
          .addImm(0)
          .addImm(0)
          .addImm(0);
      if (bindCallingConvReg(WorkItemIDReg, WorkItemIDV))
        removeLiveIn(WorkItemIDReg);
    }
  }

  /// SCC is the very last register copied in the entry block, whether it is
  /// preserved or accessed by the payload, so the register allocator has a
  /// free SGPR for its copy.
  emitInjectedPayloadPreserveSCCSave(MF, EntryMBB, EntryIt, PreservedRegs);
  if (AccessedChannels.contains(llvm::AMDGPU::SCC) &&
      !seedPhysRegChannel(llvm::AMDGPU::SCC))
    return true;

  // Kill the SVA
  if (LastSVARead)
    LastSVARead->getOperand(1).setIsKill(true);
  EntryMBB.sortUniqueLiveIns();

  /// 6. Walk over the inline assembly place holders, and lower all
  /// read/write reg intrinsics while appropriately updating the SSA updaters.

  /// The value of a channel inside the block currently being processed
  struct LocalValue {
    llvm::Register V;
    /// Whether \c V is a definition of the channel inside the block (as
    /// opposed to a cached read of its live-in value)
    bool IsDef;
  };
  /// A read of a channel's live-in value of an MBB, to be resolved once all
  /// definitions of the channel have been registered with its SSA updater
  struct PendingRead {
    llvm::MachineBasicBlock *MBB;
    llvm::MCRegister Ch;
    llvm::Register Placeholder;
  };
  llvm::SmallVector<PendingRead, 16> PendingReads;

  auto VirtRegBuilder = [&](const llvm::TargetRegisterClass *RC) {
    return MRI.createVirtualRegister(RC);
  };

  for (llvm::MachineBasicBlock &MBB : MF) {
    llvm::DenseMap<llvm::MCRegister, LocalValue> LocalValues;
    if (&MBB == &EntryMBB)
      for (const auto &[Ch, CI] : Channels)
        LocalValues[Ch] = {CI.EntryValue, true};

    for (llvm::MachineInstr &MI : llvm::make_early_inc_range(MBB)) {
      if (!MI.isInlineAsm())
        continue;
      llvm::StringRef IntrinsicName(
          MI.getOperand(llvm::InlineAsm::MIOp_AsmString).getSymbolName());
      const bool IsReadReg = IntrinsicName == "luthier::readReg";
      const bool IsWriteReg = IntrinsicName == "luthier::writeReg";
      if (!IsReadReg && !IsWriteReg)
        continue;

      auto ArgVec = getInlineAsmArgs(MI);
      if (ArgVec.size() != 2 || !ArgVec[1].second->isImm()) {
        emitError(llvm::formatv("malformed {0} placeholder", IntrinsicName)
                      .str());
        return true;
      }
      llvm::MCRegister PhysReg(ArgVec[1].second->getImm());

      auto MIBuilder = [&](int Opcode) {
        return llvm::BuildMI(MBB, MI, llvm::MIMetadata(MI), TII->get(Opcode));
      };

      llvm::SmallVector<llvm::MCRegister, 4> RegChannels;
      getRegChannels(PhysReg, *TRI, MRI, RegChannels);
      // Writes only need the current value for sub-32-bit destinations, which
      // get inserted into their 32-bit super-register
      const unsigned RegSize = TRI->getRegSizeInBits(PhysReg, MRI);
      const bool NeedsReads = IsReadReg || (RegSize < 32 && RegSize != 1);

      llvm::DenseMap<llvm::MCRegister, llvm::Register> ReadPhysRegVRegs;
      for (llvm::MCRegister Ch : RegChannels) {
        auto CIt = Channels.find(Ch);
        if (CIt == Channels.end()) {
          emitError(llvm::formatv("{0} accesses {1}, which is not declared by "
                                  "the payload's patch point",
                                  IntrinsicName, llvm::printReg(Ch, TRI))
                        .str());
          return true;
        }
        if (!NeedsReads)
          continue;
        auto LIt = LocalValues.find(Ch);
        if (LIt != LocalValues.end()) {
          ReadPhysRegVRegs[Ch] = LIt->second.V;
          continue;
        }
        llvm::Register Placeholder =
            MRI.createVirtualRegister(CIt->second.RC);
        (void)MIBuilder(llvm::AMDGPU::IMPLICIT_DEF)
            .addReg(Placeholder, llvm::RegState::Define);
        PendingReads.push_back({&MBB, Ch, Placeholder});
        LocalValues[Ch] = {Placeholder, false};
        ReadPhysRegVRegs[Ch] = Placeholder;
      }

      if (IsReadReg) {
        if (auto Err = readRegMIRProcessor(MF, ArgVec, MIBuilder,
                                           VirtRegBuilder, ReadPhysRegVRegs)) {
          Ctx.emitError(llvm::toString(std::move(Err)));
          return true;
        }
      } else {
        llvm::DenseMap<llvm::MCRegister, llvm::Register> WritePhysRegSlots;
        if (auto Err =
                writeRegMIRProcessor(MF, ArgVec, MIBuilder, VirtRegBuilder,
                                     ReadPhysRegVRegs, WritePhysRegSlots)) {
          Ctx.emitError(llvm::toString(std::move(Err)));
          return true;
        }
        for (const auto &[Ch, V] : WritePhysRegSlots) {
          auto CIt = Channels.find(Ch);
          if (CIt == Channels.end()) {
            emitError(llvm::formatv("luthier::writeReg writes {0}, which is "
                                    "not declared by the payload's patch point",
                                    llvm::printReg(Ch, TRI))
                          .str());
            return true;
          }
          // Copy the written value into the channel's register class so that
          // the PHIs created by the SSA updater are well-formed
          llvm::Register NewV = MRI.createVirtualRegister(CIt->second.RC);
          (void)MIBuilder(llvm::AMDGPU::COPY)
              .addReg(NewV, llvm::RegState::Define)
              .addReg(V);
          LocalValues[Ch] = {NewV, true};
        }
      }
      MI.eraseFromParent();
    }

    for (const auto &[Ch, LV] : LocalValues)
      if (LV.IsDef)
        Channels.find(Ch)->second.Updater->AddAvailableValue(&MBB, LV.V);
  }

  /// 7. Lower other intrinsics using the lowerIntrinsics method (you have to
  /// implement it). Note that if a read/write reg is encountered in
  /// lowerIntrinsics, it must return an error.
  (void)lowerIntrinsics(MF, IntrinsicsProcessors);

  /// 8. Now that all the SSA values associated with the physical registers have
  /// been initialized, materialize all the correct instructions and PHIs.
  for (const PendingRead &P : PendingReads) {
    llvm::Register Resolved =
        Channels.find(P.Ch)->second.Updater->GetValueInMiddleOfBlock(P.MBB);
    llvm::MachineInstr *PlaceholderDef = MRI.getUniqueVRegDef(P.Placeholder);
    MRI.replaceRegWith(P.Placeholder, Resolved);
    if (PlaceholderDef)
      PlaceholderDef->eraseFromParent();
  }

  /// For each return block, essentially perform steps 1-3/5 in the opposite
  /// order:
  for (llvm::MachineBasicBlock &MBB : MF) {
    if (!MBB.isReturnBlock())
      continue;
    const llvm::MachineBasicBlock::iterator Term = MBB.getFirstTerminator();
    auto addImplicitUse = [&](llvm::MCRegister Reg) {
      if (Term != MBB.end())
        Term->addOperand(MF, llvm::MachineOperand::CreateReg(
                                 Reg, /*isDef=*/false, /*isImp=*/true));
    };
    auto valueAtEnd = [&](llvm::MCRegister Ch) {
      return Channels.find(Ch)->second.Updater->GetValueAtEndOfBlock(&MBB);
    };
    // The SVA was killed in the entry block; Its first write in this block
    // defines it
    bool SVADefined = LastSVARead == nullptr;
    /// Whether the SVA was written in this block
    bool SVAWritten = false;
    auto writeSVALane = [&](uint8_t Lane, llvm::Register V) {
      (void)llvm::BuildMI(MBB, Term, DL,
                          TII->get(llvm::AMDGPU::V_WRITELANE_B32), SVAVGPR)
          .addReg(V)
          .addImm(Lane)
          .addReg(SVAVGPR, SVADefined ? llvm::RegState::NoFlags
                                      : llvm::RegState::Undef);
      SVADefined = true;
      SVAWritten = true;
    };

    /// 8.5. Write the SVA back first: the frame registers' lanes and every SVA
    /// lane read in the entry block. This has to precede the restores below,
    /// which make the application's registers live physical registers up to
    /// the return; the SVA values written here would otherwise have to find
    /// registers among what the application's restored values leave free.
    for (const auto &[Ch, CI] : Channels)
      if (CI.Kind == ChannelKind::FrameLane)
        writeSVALane(CI.Lane, valueAtEnd(Ch));
    for (const auto &[Lane, V] : SVALaneVRegs)
      writeSVALane(Lane, V);

    /// 9. Restore the preserved registers, while EXEC still holds the mask
    /// they were saved under; Then copy all read/written registers back to
    /// their originating physical destination, and the SV load location
    /// clobber back to its clobber location. ALL physical registers must also
    /// have an implicit use by the return instruction.
    emitInjectedPayloadPreserveRestores(MF, MBB, Term, PreservedRegs);
    for (const auto &[Ch, CI] : Channels) {
      switch (CI.Kind) {
      case ChannelKind::PhysReg:
        if (Ch == llvm::AMDGPU::SCC)
          break;
        (void)llvm::BuildMI(MBB, Term, DL, TII->get(llvm::AMDGPU::COPY), Ch)
            .addReg(valueAtEnd(Ch));
        addImplicitUse(Ch);
        break;
      case ChannelKind::SVALoadClobber:
        (void)llvm::BuildMI(MBB, Term, DL, TII->get(llvm::AMDGPU::COPY),
                            SVALoadClobberLocation)
            .addReg(valueAtEnd(Ch));
        addImplicitUse(SVALoadClobberLocation);
        break;
      case ChannelKind::FrameLane:
      case ChannelKind::Exec:
      case ChannelKind::DeadSVALoadDest:
        break;
      }
    }
    // SCC is the last channel restored, mirroring the entry block
    if (Channels.contains(llvm::AMDGPU::SCC)) {
      (void)llvm::BuildMI(MBB, Term, DL, TII->get(llvm::AMDGPU::COPY),
                          llvm::AMDGPU::SCC)
          .addReg(valueAtEnd(llvm::AMDGPU::SCC));
      addImplicitUse(llvm::AMDGPU::SCC);
    }

    /// 10. Copy the EXEC mask's virtual register value back to the EXEC mask
    /// register.
    if (IsWave32) {
      (void)llvm::BuildMI(MBB, Term, DL, TII->get(llvm::AMDGPU::COPY), ExecReg)
          .addReg(valueAtEnd(llvm::AMDGPU::EXEC_LO));
    } else {
      llvm::Register ExecVReg =
          MRI.createVirtualRegister(&llvm::AMDGPU::SReg_64_XEXECRegClass);
      (void)llvm::BuildMI(MBB, Term, DL, TII->get(llvm::AMDGPU::REG_SEQUENCE),
                          ExecVReg)
          .addReg(valueAtEnd(llvm::AMDGPU::EXEC_LO))
          .addImm(llvm::AMDGPU::sub0)
          .addReg(valueAtEnd(llvm::AMDGPU::EXEC_HI))
          .addImm(llvm::AMDGPU::sub1);
      (void)llvm::BuildMI(MBB, Term, DL, TII->get(llvm::AMDGPU::COPY), ExecReg)
          .addReg(ExecVReg);
    }
    addImplicitUse(ExecReg);

    /// 12. Mark the SVA load location an implicit use of all return
    /// instructions. The SVA is only a live-in of the entry block; If it was
    /// not written in a non-entry return block, implicitly define it so that
    /// its use by the return instruction is not undefined.
    if (!SVAWritten && &MBB != &EntryMBB)
      (void)llvm::BuildMI(MBB, Term, DL,
                          TII->get(llvm::TargetOpcode::IMPLICIT_DEF), SVAVGPR);
    addImplicitUse(SVAVGPR);
  }

  return true;
}

llvm::PreservedAnalyses
IntrinsicMIRLoweringPass::run(Prototype &IP, PrototypeAnalysisManager &IPAM) {
  const StateValueArraySpecs &SVASpecs =
      IPAM.getResult<StateValueArraySpecsAnalysis>(IP);
  const InjectedPayloadAndInstPoint &IPIP =
      IPAM.getResult<InjectedPayloadAndInstPointAnalysis>(IP);
  const SVStorageAndLoadLocations &SVLocations =
      IPAM.getResult<SVStorageAndLoadLocationsAnalysis>(IP);
  const IPPredicatedLiveness &IPLiveness =
      IPAM.getResult<IPPredicatedLivenessAnalysis>(IP);
  const IPPredicatedCFG &IPCFG = IPAM.getResult<IPPredCFGAnalysis>(IP).getVecCFG();

  bool Changed = false;
  /// Payloads given a new entry block
  llvm::SmallVector<llvm::MachineFunction *, 16> CFGChangedPayloads;

  llvm::Module &IModule = IP.getInstrumentationModule();
  llvm::LLVMContext &Ctx = IModule.getContext();

  llvm::ModuleAnalysisManager &IMAM =
      IPAM.getResult<IModuleAnalysisManagerPrototypeProxy>(IP).getManager();

  const auto &IntrinsicsProcessors =
      IMAM.getResult<IntrinsicsProcessorsAnalysis>(IModule);

  llvm::FunctionAnalysisManager &IModuleFAM =
      IMAM.getResult<llvm::FunctionAnalysisManagerModuleProxy>(IModule)
          .getManager();

  for (llvm::Function &F : IModule) {
    if (F.isDeclaration())
      continue;
    auto MF = [&]() -> llvm::MachineFunction * {
      if (auto *MFRes =
              IModuleFAM.getCachedResult<llvm::MachineFunctionAnalysis>(F))
        return &MFRes->getMF();
      return nullptr;
    }();
    if (!MF)
      continue;

    if (F.hasFnAttribute(InjectedPayloadAttribute)) {
      // Restore the `naked` attribute that Prototype::createInjectedPayload
      // intentionally leaves off (see the comment there for why): ISel and
      // AMDGPUAttributor have already run, so the Attributor-framework skip
      // for naked functions no longer matters, and setting it here still
      // gets it in place before LLVM's PrologEpilogInserter sees the MF, so
      // Luthier's InjectedPayloadPEIPass remains the sole owner of the
      // payload's frame.
      F.addFnAttr(llvm::Attribute::Naked);
      const llvm::MachineInstr *PatchPoint =
          IPIP.contains(F) ? IPIP.at(F) : nullptr;
      const InstPointSVALoadPlan *LoadPlan =
          PatchPoint
              ? SVLocations.getStateValueArrayLoadPlanForInstPoint(*PatchPoint)
              : nullptr;
      if (!PatchPoint || !LoadPlan) {
        Ctx.emitError(llvm::toString(LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
            "IntrinsicMIRLoweringPass: injected payload {0} has no patch point "
            "or SVA load plan.",
            F.getName()))));
        continue;
      }
      llvm::LivePhysRegs LiveAtPatchPoint;
      const bool HasLiveness = computeLiveOutAtPatchPoint(
          *PatchPoint, IPCFG, IPLiveness, LiveAtPatchPoint);
      const InjectedPayloadSideEffects &SideEffects =
          IModuleFAM.getResult<InjectedPayloadSideEffectsAnalysis>(F);
      if (processInjectedPayload(*MF, IntrinsicsProcessors, SVASpecs,
                                 *PatchPoint, *LoadPlan,
                                 HasLiveness ? &LiveAtPatchPoint : nullptr,
                                 SideEffects)) {
        Changed = true;
        CFGChangedPayloads.push_back(MF);
      }
    } else {
      Changed |= lowerIntrinsics(*MF, IntrinsicsProcessors);
    }
  }

  if (!Changed)
    return llvm::PreservedAnalyses::all();

  // Drop the cached MachineFunction analyses of every payload given a new
  // entry block.
  //
  // The splice adds a MachineBasicBlock, which invalidates every analysis
  // keyed on block numbers — \c MachineDominatorTree ,
  // \c MachinePostDominatorTree , \c MachineLoopInfo and friends. Their
  // \c DomTreeNodes vectors are sized \c getMaxNumber(MF)+1 at build time,
  // so the new block's index lands one past the end; \c SILowerControlFlowPass
  // takes both trees from the cache unchecked and segfaults on it.
  //
  // This has to be done by hand: the
  // \c IModuleMachineFunctionAnalysisManagerPrototypeProxy is registered but
  // never requested, so withholding it from the returned
  // \c PreservedAnalyses clears nothing, and the instrumentation module's
  // \c llvm::MachineFunctionAnalysisManagerModuleProxy is deliberately
  // re-preserved by \c runModulePass because its hook clears the whole
  // manager. Clearing per-MF entries does not endanger the MachineFunctions
  // themselves, which the instrumentation module's FunctionAnalysisManager
  // owns.
  if (!CFGChangedPayloads.empty()) {
    llvm::MachineFunctionAnalysisManager &IModuleMFAM =
        IMAM.getResult<llvm::MachineFunctionAnalysisManagerModuleProxy>(IModule)
            .getManager();
    for (llvm::MachineFunction *MF : CFGChangedPayloads)
      IModuleMFAM.invalidate(*MF, llvm::PreservedAnalyses::none());
  }

  // Preserve the outer MAM proxy so the Prototype adaptor doesn't
  // wipe every cached module-level analysis for both modules on the way out —
  // downstream passes still need the cached MachineFunctionAnalysis results
  // for the instrumentation module we just mutated.
  llvm::PreservedAnalyses PA = llvm::PreservedAnalyses::none();
  // This pass rewrites MIR inside the instrumentation module. It does not
  // touch the target module at all, and it handles its own module's MIR in
  // place rather than through an analysis, so every inner analysis-manager
  // proxy stays valid; only Prototype-level analyses derived from the
  // instrumentation module's MIR are dropped.
  PA.preserve<TargetModuleAnalysisManagerPrototypeProxy>();
  PA.preserve<TargetFunctionAnalysisManagerPrototypeProxy>();
  PA.preserve<TargetMachineFunctionAnalysisManagerPrototypeProxy>();
  PA.preserve<IModuleAnalysisManagerPrototypeProxy>();
  PA.preserve<IModuleFunctionAnalysisManagerPrototypeProxy>();
  PA.preserve<IModuleMachineFunctionAnalysisManagerPrototypeProxy>();
  // The SVA specs derived by StateValueArraySpecsAnalysis depend only on
  // the IModule's IR call sites and target-module entry-point metadata,
  // neither of which this pass modifies. Preserve it explicitly.
  PA.preserve<StateValueArraySpecsAnalysis>();
  return PA;
}

} // namespace luthier
