//===-- InjectedPayloadPEIPass.cpp ----------------------------------------===//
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
/// Implements Luthier's Injected Payload Prologue and Epilogue insertion pass.
//===----------------------------------------------------------------------===//
#include "luthier/ToolCodeGen/InjectedPayloadPEIPass.h"
#include "luthier/Common/GenericLuthierError.h"
#include "luthier/LLVM/streams.h"
#include "luthier/ToolCodeGen/FunctionAnnotations.h"
#include "luthier/ToolCodeGen/IPPredicatedCFG.h"
#include "luthier/ToolCodeGen/IPPredicatedLivenessPass.h"
#include "luthier/ToolCodeGen/InjectedPayloadAndInstPointAnalysis.h"
#include "luthier/ToolCodeGen/InjectedPayloadSideEffectsAnalysis.h"
#include "luthier/ToolCodeGen/MIRConvenience.h"
#include "luthier/ToolCodeGen/ParentPrototypeAnalysis.h"
#include "luthier/ToolCodeGen/PredicatedMachineBasicBlock.h"
#include "luthier/ToolCodeGen/Prototype.h"
#include "luthier/ToolCodeGen/SVStorageAndLoadLocations.h"
#include "luthier/ToolCodeGen/StateValueArraySpecs.h"
#include "luthier/ToolCodeGen/StateValueArrayStorage.h"

#include <AMDGPU.h>
#include <GCNSubtarget.h>
#include <SIDefines.h>
#include <SIMachineFunctionInfo.h>
#include <Utils/AMDGPUBaseInfo.h>
#include <llvm/CodeGen/LivePhysRegs.h>
#include <llvm/CodeGen/MachineFrameInfo.h>
#include <llvm/CodeGen/MachineFunction.h>
#include <llvm/CodeGen/MachineInstrBuilder.h>
#include <llvm/CodeGen/MachinePassManager.h>
#include <llvm/CodeGen/MachineRegisterInfo.h>
#include <llvm/CodeGen/TargetInstrInfo.h>
#include <llvm/CodeGen/TargetRegisterInfo.h>
#include <llvm/IR/Function.h>
#include <llvm/Support/Debug.h>
#include <llvm/Support/FormatVariadic.h>

#undef DEBUG_TYPE
#define DEBUG_TYPE "luthier-injected-payload-pei"

namespace luthier {

llvm::PreservedAnalyses
InjectedPayloadPEIPass::run(llvm::MachineFunction &MF,
                            llvm::MachineFunctionAnalysisManager &MFAM) {
  // Skip anything that isn't an injected payload
  llvm::Function &F = MF.getFunction();
  if (!F.hasFnAttribute(InjectedPayloadAttribute)) {
    LLVM_DEBUG(luthier::dbgs()
               << F.getName() << " is not an injected payload; skipping.\n");
    return llvm::PreservedAnalyses::all();
  }

  LLVM_DEBUG(luthier::dbgs()
             << "Running InjectedPayloadPEIPass on " << F.getName() << "\n");

  llvm::LLVMContext &Ctx = F.getContext();
  const auto &ST = MF.getSubtarget<llvm::GCNSubtarget>();
  const auto *TII = ST.getInstrInfo();
  llvm::MachineFrameInfo &MFI = MF.getFrameInfo();
  const auto *SIMFI = MF.getInfo<llvm::SIMachineFunctionInfo>();

  llvm::Module &IModule = *F.getParent();
  const auto &MAMProxy =
      MFAM.getResult<llvm::ModuleAnalysisManagerMachineFunctionProxy>(MF);
  const auto &PAMProxy =
      MFAM.getResult<PrototypeAnalysisManagerMachineFunctionProxy>(MF);

  auto P = [&]() -> Prototype * {
    if (auto *PPA = MAMProxy.getCachedResult<ParentPrototypeAnalysis>(IModule);
        PPA) {
      return PPA->getPrototype();
    }
    return nullptr;
  }();
  if (!P) {
    Ctx.emitError(llvm::toString(LUTHIER_MAKE_GENERIC_ERROR(
        llvm::formatv("IModule's Prototype was not cached with the "
                      "ParentPrototypeAnalysis"))));
    return llvm::PreservedAnalyses::all();
  }

  const auto *IPIP =
      PAMProxy.getCachedResult<InjectedPayloadAndInstPointAnalysis>(*P);
  if (!IPIP) {
    Ctx.emitError(llvm::toString(LUTHIER_MAKE_GENERIC_ERROR(
        "InjectedPayloadAndInstPointAnalysis is required but not cached.")));
    return llvm::PreservedAnalyses::all();
  }
  if (!IPIP->contains(F)) {
    LLVM_DEBUG(luthier::dbgs()
               << F.getName()
               << " has no recorded insertion point; skipping.\n");
    return llvm::PreservedAnalyses::all();
  }
  const llvm::MachineInstr *TargetMI = IPIP->at(F);

  /// TODO: Handle M0 and MODE register values in the frame

  const auto *TRI = ST.getRegisterInfo();

  const SVStorageAndLoadLocations *StateValueLocations =
      PAMProxy.getCachedResult<SVStorageAndLoadLocationsAnalysis>(*P);
  if (!StateValueLocations) {
    Ctx.emitError(llvm::toString(LUTHIER_MAKE_GENERIC_ERROR(
        "SV locations analysis has not been cached")));
    return llvm::PreservedAnalyses::all();
  }

  const InstPointSVALoadPlan *LoadPlan =
      StateValueLocations->getStateValueArrayLoadPlanForInstPoint(*TargetMI);
  if (!LoadPlan) {
    Ctx.emitError(llvm::toString(LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
        "No SVA load plan recorded for instrumentation point in {0}",
        F.getName()))));
    return llvm::PreservedAnalyses::all();
  }
  auto &StateValueStorage = LoadPlan->StateValueStorageLocation;

  // Pull the finalized SVA specs from the Prototype-level analysis
  const StateValueArraySpecs *SpecsPtr =
      PAMProxy.getCachedResult<StateValueArraySpecsAnalysis>(*P);
  if (!SpecsPtr) {
    Ctx.emitError(llvm::toString(LUTHIER_MAKE_GENERIC_ERROR(
        "StateValueArraySpecsAnalysis result has not been cached")));
    return llvm::PreservedAnalyses::all();
  }
  const StateValueArraySpecs &Specs = *SpecsPtr;

  const IPPredicatedLiveness *IPLiveness =
      PAMProxy.getCachedResult<IPPredicatedLivenessAnalysis>(*P);
  const IPPredCFGAnalysis::Result *IPCFGResult =
      PAMProxy.getCachedResult<IPPredCFGAnalysis>(*P);
  if (!IPLiveness || !IPCFGResult) {
    Ctx.emitError(llvm::toString(LUTHIER_MAKE_GENERIC_ERROR(
        "IPPredicatedLivenessAnalysis / IPPredCFGAnalysis not cached; "
        "InjectedPayloadPEIPass cannot compute target-MI liveness.")));
    return llvm::PreservedAnalyses::all();
  }
  const IPPredicatedCFG &IPCFG = IPCFGResult->getVecCFG();

  const llvm::MCRegister SVAVGPR = LoadPlan->StateValueArrayLoadVGPR;

  // ---- Frame registers of the payload -------------------------------------
  //
  // These are the registers the payload's calling convention owns for its
  // frame: the instrumentation stack V# (s[0:3]), the stack pointer, and the
  // frame pointer. Their SVA spill lanes are the ones IntrinsicMIRLoweringPass
  // reads the app's values of them from (and writes them back to on exit), so
  // the classification here must match the \c FrameLanes list over there.
  const llvm::MCRegister PayloadSPReg = SIMFI->getStackPtrOffsetReg();
  const llvm::MCRegister PayloadFPReg = SIMFI->getFrameOffsetReg();
  const llvm::MCRegister PayloadPSBReg = SIMFI->getScratchRSrcReg();
  // The flat scratch spill lanes are only reserved on targets with an absolute
  // flat scratch
  const std::optional<uint8_t> FSSpillLane = Specs.getScratchSpillLane();
  const std::optional<uint8_t> FSStoreLane = Specs.getScratchStoreLane();
  if (FSSpillLane && !FSStoreLane) {
    Ctx.emitError(llvm::toString(LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
        "{0}: the SVA has flat scratch spill lanes but no flat scratch store "
        "lanes",
        F.getName()))));
    return llvm::PreservedAnalyses::all();
  }
  // FLAT_SCR is not an addressable SGPR on GFX10+; It can only be accessed
  // via S_GETREG_B32 / S_SETREG_B32
  const bool FSViaHwReg = ST.getGeneration() >= llvm::AMDGPUSubtarget::GFX10;

  // ---- App liveness at the patch point ------------------------------------
  //
  // Mirrors \c computeLiveOutAtPatchPoint in IntrinsicMIRLoweringPass: the
  // walk steps backward up to, but not including, the patch point itself.
  // When the patch point's MBB is not part of the IP CFG, no liveness is
  // available and every frame register is conservatively preserved.
  const llvm::MachineBasicBlock &TargetMBB = *TargetMI->getParent();
  llvm::LivePhysRegs LiveAtPatchPoint(
      *TargetMBB.getParent()->getSubtarget().getRegisterInfo());
  const bool HasLiveness = IPCFG.contains(TargetMBB);
  if (HasLiveness) {
    const PredicatedMachineBasicBlock &TargetPMBB = IPCFG.at(TargetMBB);
    if (const llvm::LivePhysRegs *LO =
            IPLiveness->getPMBBActiveLiveOuts(TargetPMBB))
      for (llvm::MCPhysReg R : *LO)
        LiveAtPatchPoint.addReg(R);
    if (const llvm::LivePhysRegs *LO =
            IPLiveness->getPMBBInactiveLiveOuts(TargetPMBB))
      for (llvm::MCPhysReg R : *LO)
        LiveAtPatchPoint.addReg(R);
    for (auto It = TargetMBB.rbegin(), End = TargetMBB.rend();
         It != End && &*It != TargetMI; ++It)
      LiveAtPatchPoint.stepBackward(*It);
  }
  /// Same predicate as \c MustPreserve in IntrinsicMIRLoweringPass
  auto isLiveAtPatchPoint = [&](llvm::MCRegister Reg) {
    return !HasLiveness || LiveAtPatchPoint.contains(Reg);
  };

  const bool SpillSP = isLiveAtPatchPoint(PayloadSPReg);
  const bool SpillFP = isLiveAtPatchPoint(PayloadFPReg);
  bool SpillPSBSub[4];
  for (unsigned I = 0; I < 4; ++I)
    SpillPSBSub[I] = isLiveAtPatchPoint(TRI->getSubReg(
        PayloadPSBReg, llvm::SIRegisterInfo::getSubRegFromChannel(I)));

  /// \returns \c true if the payload needs a distinct FP set up. Mirrors
  /// \c SIFrameLowering::hasFPImpl
  auto payloadNeedsFPSetup = [&]() {
    if (MFI.hasVarSizedObjects() || MFI.hasStackMap() || MFI.hasPatchPoint())
      return true;
    if (MFI.isFrameAddressTaken())
      return true;
    if (TRI->hasStackRealignment(MF))
      return true;
    if (MFI.hasCalls() && !SIMFI->isEntryFunction() && MFI.getStackSize() != 0)
      return true;
    return false;
  };

  if (!SVAVGPR) {
    Ctx.emitError(llvm::toString(LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
        "{0} has no SVA VGPR assigned to it.", F.getName()))));
    return llvm::PreservedAnalyses::all();
  }

  // Wait on every outstanding memory operation before the payload touches any
  // register.
  // FIXME: Look at the outstanding waitcnt operations instead of a blanket wait
  llvm::MachineBasicBlock &EntryMBB = MF.front();
  llvm::MachineInstr *EntryWait = nullptr;
  {
    const llvm::AMDGPU::IsaVersion IV =
        llvm::AMDGPU::getIsaVersion(ST.getCPU());
    EntryWait =
        llvm::BuildMI(EntryMBB, EntryMBB.SkipPHIsAndLabels(EntryMBB.begin()),
                      llvm::DebugLoc(), TII->get(llvm::AMDGPU::S_WAITCNT))
            .addImm(llvm::AMDGPU::encodeWaitcnt(IV, /*Vmcnt=*/0, /*Expcnt=*/0,
                                                /*Lgkmcnt=*/0))
            .getInstr();
  }

  // ---- Emit the prologue ------------------------------------------------
  //
  // Everything is inserted right after the entry wait, in order.
  const llvm::MachineBasicBlock::iterator EntryInsertPt =
      std::next(EntryWait->getIterator());

  auto ensureLiveIn = [](llvm::MachineBasicBlock &MBB, llvm::MCRegister Reg) {
    if (!MBB.isLiveIn(Reg))
      MBB.addLiveIn(Reg);
  };

  /// Declares the SVA VGPR live-in on \p MBB when nothing in this payload
  /// defines it.
  auto declareSVALiveIn = [&](llvm::MachineBasicBlock &MBB) {
    if (StateValueStorage.requiresLoadAndStoreBeforeUse())
      return;
    ensureLiveIn(MBB, SVAVGPR);
  };

  declareSVALiveIn(EntryMBB);

  // If the SVS isn't already a free VGPR, load the SVA into the SVA VGPR.
  if (StateValueStorage.requiresLoadAndStoreBeforeUse())
    StateValueStorage.emitCodeToLoadSVA(*EntryInsertPt, SVAVGPR);

  // Wait on every outstanding memory operation before setting up the frame,
  // so that the SVA load and the registers scavenged for it are not hazards
  // to the frame setup below.
  // FIXME: Look at the outstanding waitcnt operations instead of a blanket wait
  (void)llvm::BuildMI(EntryMBB, EntryInsertPt, llvm::DebugLoc(),
                      TII->get(llvm::AMDGPU::S_WAITCNT))
      .addImm(llvm::AMDGPU::encodeWaitcnt(
          llvm::AMDGPU::getIsaVersion(ST.getCPU()), /*Vmcnt=*/0, /*Expcnt=*/0,
          /*Lgkmcnt=*/0));

  auto subRegOf = [&](llvm::MCRegister BaseReg, unsigned Channel) {
    return llvm::MCRegister(TRI->getSubReg(
        BaseReg, llvm::SIRegisterInfo::getSubRegFromChannel(Channel)));
  };

  auto emitWriteLane = [&](llvm::MachineBasicBlock &MBB,
                           llvm::MachineBasicBlock::iterator InsertPt,
                           llvm::MCRegister Src, uint8_t Lane, bool KillSrc) {
    (void)llvm::BuildMI(MBB, InsertPt, llvm::DebugLoc(),
                        TII->get(llvm::AMDGPU::V_WRITELANE_B32), SVAVGPR)
        .addReg(Src, llvm::getKillRegState(KillSrc))
        .addImm(Lane)
        .addReg(SVAVGPR);
  };

  auto emitReadLane = [&](llvm::MachineBasicBlock &MBB,
                          llvm::MachineBasicBlock::iterator InsertPt,
                          llvm::MCRegister Dst, uint8_t Lane) {
    (void)llvm::BuildMI(MBB, InsertPt, llvm::DebugLoc(),
                        TII->get(llvm::AMDGPU::V_READLANE_B32), Dst)
        .addReg(SVAVGPR)
        .addImm(Lane);
  };

  // 1. Spill the app's values of the payload's frame registers that are live
  // at the patch point into their SVA spill lanes, so that
  // IntrinsicMIRLoweringPass's lane reads recover them. This must happen
  // before any of them is clobbered below.
  if (SpillSP) {
    ensureLiveIn(EntryMBB, PayloadSPReg);
    emitWriteLane(EntryMBB, EntryInsertPt, PayloadSPReg,
                  StateValueArraySpecs::getStackPointerRegSpillLane(),
                  /*KillSrc=*/true);
  }
  if (SpillFP) {
    ensureLiveIn(EntryMBB, PayloadFPReg);
    emitWriteLane(EntryMBB, EntryInsertPt, PayloadFPReg,
                  StateValueArraySpecs::getFramePointerRegSpillLane(),
                  /*KillSrc=*/true);
  }
  for (unsigned I = 0; I < 4; ++I) {
    if (!SpillPSBSub[I])
      continue;
    const llvm::MCRegister Sub = subRegOf(PayloadPSBReg, I);
    ensureLiveIn(EntryMBB, Sub);
    emitWriteLane(
        EntryMBB, EntryInsertPt, Sub,
        static_cast<uint8_t>(StateValueArraySpecs::getRsrcBufferSpillLane() +
                             I),
        /*KillSrc=*/true);
  }

  // 2. On targets with absolute flat scratch, always spill the app's flat
  // scratch into its SVA spill lanes, and load the instrumentation's flat
  // scratch from the SVA's flat scratch store lanes, regardless of the payload
  // using it.
  if (FSSpillLane) {
    using namespace llvm::AMDGPU::Hwreg;
    const int16_t FSHwRegs[2] = {
        int16_t(HwregEncoding::encode(ID_FLAT_SCR_LO, 0, 32)),
        int16_t(HwregEncoding::encode(ID_FLAT_SCR_HI, 0, 32))};
    for (unsigned I = 0; I < 2; ++I) {
      const auto SpillLane = static_cast<uint8_t>(*FSSpillLane + I);
      const auto StoreLane = static_cast<uint8_t>(*FSStoreLane + I);
      if (FSViaHwReg) {
        // Stage through the payload's SP register; its app value (if live)
        // has already been spilled above
        (void)llvm::BuildMI(EntryMBB, EntryInsertPt, llvm::DebugLoc(),
                            TII->get(llvm::AMDGPU::S_GETREG_B32), PayloadSPReg)
            .addImm(FSHwRegs[I]);
        emitWriteLane(EntryMBB, EntryInsertPt, PayloadSPReg, SpillLane,
                      /*KillSrc=*/true);
        emitReadLane(EntryMBB, EntryInsertPt, PayloadSPReg, StoreLane);
        (void)llvm::BuildMI(EntryMBB, EntryInsertPt, llvm::DebugLoc(),
                            TII->get(llvm::AMDGPU::S_SETREG_B32))
            .addReg(PayloadSPReg, llvm::RegState::Kill)
            .addImm(FSHwRegs[I]);
      } else {
        const llvm::MCRegister Sub = subRegOf(llvm::AMDGPU::FLAT_SCR, I);
        ensureLiveIn(EntryMBB, Sub);
        emitWriteLane(EntryMBB, EntryInsertPt, Sub, SpillLane,
                      /*KillSrc=*/true);
        emitReadLane(EntryMBB, EntryInsertPt, Sub, StoreLane);
      }
    }
  }

  // 3. Set up the instrumentation stack: load the instrumentation stack V#
  // into s[0:3], and set up the stack and frame pointers.
  for (unsigned I = 0; I < 4; ++I)
    emitReadLane(EntryMBB, EntryInsertPt, subRegOf(PayloadPSBReg, I),
                 static_cast<uint8_t>(
                     StateValueArraySpecs::getBufferRsrcStoreLane() + I));
  {
    // The instrumentation stack is pinned to the start of the wavefront's
    // private segment, so the bottom of it is the constant zero and there is
    // nothing to read out of the SVA. Its first slots are reserved (see
    // \c InstrumentationSlotsReservation ); the payload's own frame starts
    // above them. The value is in SP-register units: bytes under flat scratch,
    // wave-swizzled bytes otherwise.
    const unsigned ScaleFactor = getScratchScaleFactor(ST);
    const unsigned FrameBase = InstrumentationSlotsReservation * ScaleFactor;
    if (payloadNeedsFPSetup()) {
      // The payload addresses its frame objects through the FP; Place the
      // frame at the base of the payload stack and move the SP above it so
      // that callees do not clobber it.
      (void)llvm::BuildMI(EntryMBB, EntryInsertPt, llvm::DebugLoc(),
                          TII->get(llvm::AMDGPU::S_MOV_B32), PayloadFPReg)
          .addImm(FrameBase);
      (void)llvm::BuildMI(EntryMBB, EntryInsertPt, llvm::DebugLoc(),
                          TII->get(llvm::AMDGPU::S_MOV_B32), PayloadSPReg)
          .addImm(FrameBase + MFI.getStackSize() * ScaleFactor);
    } else {
      (void)llvm::BuildMI(EntryMBB, EntryInsertPt, llvm::DebugLoc(),
                          TII->get(llvm::AMDGPU::S_MOV_B32), PayloadSPReg)
          .addImm(FrameBase);
      (void)llvm::BuildMI(EntryMBB, EntryInsertPt, llvm::DebugLoc(),
                          TII->get(llvm::AMDGPU::S_MOV_B32), PayloadFPReg)
          .addImm(0);
    }
  }

  // ---- Emit the symmetric epilogue at every return block ----------------
  for (llvm::MachineBasicBlock &MBB : MF) {
    if (!MBB.isReturnBlock())
      continue;
    // A payload with more than one block reaches its returns without ever
    // defining the SVA VGPR, so those blocks need the same live-in as the
    // entry; for a single-block payload this is the entry block and the call
    // is a no-op.
    declareSVALiveIn(MBB);
    auto FirstTerm = MBB.getFirstTerminator();

    /// Tags the terminator with an implicit use of \p Reg so the live-out is
    /// visible to anything that walks operand-level liveness post-PEI.
    auto addImplicitUseToTerm = [&](llvm::MCRegister Reg) {
      if (FirstTerm != MBB.end())
        FirstTerm->addOperand(llvm::MachineOperand::CreateReg(
            Reg, /*isDef=*/false, /*isImp=*/true));
    };

    // Reverse order of the prologue: flat scratch, then the frame registers,
    // then the SVS store. IntrinsicMIRLoweringPass has already written the
    // app's (possibly payload-modified) frame register values back into
    // their spill lanes by this point.
    if (FSSpillLane) {
      using namespace llvm::AMDGPU::Hwreg;
      const int16_t FSHwRegs[2] = {
          int16_t(HwregEncoding::encode(ID_FLAT_SCR_LO, 0, 32)),
          int16_t(HwregEncoding::encode(ID_FLAT_SCR_HI, 0, 32))};
      for (unsigned I = 0; I < 2; ++I) {
        const auto SpillLane = static_cast<uint8_t>(*FSSpillLane + I);
        if (FSViaHwReg) {
          // The payload's frame is dead at this point, so its SP register is
          // free to stage through; It is restored below if the app needs it.
          emitReadLane(MBB, FirstTerm, PayloadSPReg, SpillLane);
          (void)llvm::BuildMI(MBB, FirstTerm, llvm::DebugLoc(),
                              TII->get(llvm::AMDGPU::S_SETREG_B32))
              .addReg(PayloadSPReg, llvm::RegState::Kill)
              .addImm(FSHwRegs[I]);
        } else {
          const llvm::MCRegister Sub = subRegOf(llvm::AMDGPU::FLAT_SCR, I);
          emitReadLane(MBB, FirstTerm, Sub, SpillLane);
          addImplicitUseToTerm(Sub);
        }
      }
    }
    for (unsigned I = 0; I < 4; ++I) {
      if (!SpillPSBSub[I])
        continue;
      const llvm::MCRegister Sub = subRegOf(PayloadPSBReg, I);
      emitReadLane(
          MBB, FirstTerm, Sub,
          static_cast<uint8_t>(StateValueArraySpecs::getRsrcBufferSpillLane() +
                               I));
      addImplicitUseToTerm(Sub);
    }
    if (SpillFP) {
      emitReadLane(MBB, FirstTerm, PayloadFPReg,
                   StateValueArraySpecs::getFramePointerRegSpillLane());
      addImplicitUseToTerm(PayloadFPReg);
    }
    if (SpillSP) {
      emitReadLane(MBB, FirstTerm, PayloadSPReg,
                   StateValueArraySpecs::getStackPointerRegSpillLane());
      addImplicitUseToTerm(PayloadSPReg);
    }
    // Emit at FirstTerm of THIS return block, not at the entry point
    if (StateValueStorage.requiresLoadAndStoreBeforeUse() &&
        FirstTerm != MBB.end())
      StateValueStorage.emitCodeToStoreSVA(*FirstTerm, SVAVGPR);
  }

  LLVM_DEBUG({
    luthier::dbgs() << "After InjectedPayloadPEIPass on " << F.getName()
                    << ":\n";
    MF.print(luthier::dbgs());
  });

  return llvm::PreservedAnalyses::none();
}

} // namespace luthier
