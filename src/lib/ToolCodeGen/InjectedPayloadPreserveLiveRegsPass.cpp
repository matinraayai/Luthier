//===-- InjectedPayloadPreserveLiveRegsPass.cpp ---------------------------===//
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
/// \file
/// Implements the per-injected-payload live register preservation utilities
/// driven by \c IntrinsicMIRLoweringPass.
//===----------------------------------------------------------------------===//
#include "luthier/ToolCodeGen/InjectedPayloadPreserveLiveRegsPass.h"
#include "luthier/LLVM/streams.h"
#include "luthier/ToolCodeGen/FunctionAnnotations.h"
#include "luthier/ToolCodeGen/InjectedPayloadSideEffectsAnalysis.h"
#include "luthier/ToolCodeGen/MIRConvenience.h"
#include <AMDGPU.h>
#include <GCNSubtarget.h>
#include <SIInstrInfo.h>
#include <SIMachineFunctionInfo.h>
#include <llvm/ADT/BitVector.h>
#include <llvm/CodeGen/LivePhysRegs.h>
#include <llvm/CodeGen/MachineBasicBlock.h>
#include <llvm/CodeGen/MachineFunction.h>
#include <llvm/CodeGen/MachineFunctionAnalysis.h>
#include <llvm/CodeGen/MachineInstrBuilder.h>
#include <llvm/CodeGen/MachineOperand.h>
#include <llvm/CodeGen/MachinePassManager.h>
#include <llvm/CodeGen/MachineRegisterInfo.h>
#include <llvm/CodeGen/TargetOpcodes.h>
#include <llvm/CodeGen/TargetRegisterInfo.h>
#include <llvm/CodeGen/TargetSubtargetInfo.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/PassManager.h>
#include <llvm/Support/Debug.h>

#undef DEBUG_TYPE
#define DEBUG_TYPE "luthier-payload-preserve-live-regs"

namespace luthier {

llvm::SmallVector<llvm::MCPhysReg, 16> computeInjectedPayloadPreservedRegs(
    const llvm::MachineFunction &PayloadMF,
    const llvm::MachineInstr &PatchPoint,
    const llvm::LivePhysRegs &LiveAtPatchPoint,
    const InjectedPayloadSideEffects &SideEffects,
    llvm::ArrayRef<llvm::MCRegister> Excluded) {
  const llvm::MachineFunction &TMF = *PatchPoint.getMF();
  const llvm::TargetRegisterInfo &TargetTRI =
      *TMF.getSubtarget().getRegisterInfo();
  const auto &TargetST = TMF.getSubtarget<llvm::GCNSubtarget>();
  const auto *TargetSIMFI = TMF.getInfo<llvm::SIMachineFunctionInfo>();

  // The registers deliberately left to InjectedPayloadPEIPass, which saves
  // and restores them only if the payload actually needs scratch/frame setup.
  llvm::LivePhysRegs FrameOwnedRegs(TargetTRI);
  if (!TargetST.hasArchitectedFlatScratch() && !TargetST.enableFlatScratch()) {
    if (llvm::MCRegister PSB = TargetSIMFI->getPreloadedReg(
            llvm::AMDGPUFunctionArgInfo::PRIVATE_SEGMENT_BUFFER))
      FrameOwnedRegs.addReg(PSB);
  }
  if (!TargetST.hasArchitectedFlatScratch())
    FrameOwnedRegs.addReg(llvm::AMDGPU::FLAT_SCR);
  if (llvm::MCRegister SP = TargetSIMFI->getStackPtrOffsetReg())
    FrameOwnedRegs.addReg(SP);
  if (llvm::MCRegister FP = TargetSIMFI->getFrameOffsetReg())
    FrameOwnedRegs.addReg(FP);

  // Compute Preserve at regunit granularity:
  //   preserveUnits = regunits(LiveOut(PATCHPOINT))
  //                 \ regunits(payload reads U writes U Excluded)
  // then coalesce those regunits back into phys regs of at most 64 bits,
  // preferring the widest super-reg whose regunits all remain in
  // preserveUnits. Working at unit granularity avoids preserving a live 64-bit
  // pair whose halves the payload just wrote, and deduplicates the
  // subregs_inclusive expansion that \c LivePhysRegs hands back (a live 64-bit
  // pair also carries its 32-bit halves and their 16-bit slices).
  llvm::BitVector LiveUnits(TargetTRI.getNumRegUnits());
  for (llvm::MCPhysReg R : LiveAtPatchPoint)
    for (llvm::MCRegUnit U : TargetTRI.regunits(R))
      LiveUnits.set(static_cast<unsigned>(U));
  llvm::BitVector RemovedUnits(TargetTRI.getNumRegUnits());
  auto removeReg = [&](llvm::MCRegister R) {
    for (llvm::MCRegUnit U : TargetTRI.regunits(R))
      RemovedUnits.set(static_cast<unsigned>(U));
  };
  for (llvm::MCRegister R : SideEffects.reads())
    removeReg(R);
  for (llvm::MCRegister R : SideEffects.writes())
    removeReg(R);
  for (llvm::MCRegister R : Excluded)
    if (R)
      removeReg(R);
  // A register the payload cannot write needs no save/restore.
  const llvm::MachineRegisterInfo &PayloadMRI = PayloadMF.getRegInfo();
  for (llvm::MCPhysReg R : LiveAtPatchPoint)
    if (PayloadMRI.isConstantPhysReg(R))
      removeReg(R);
  llvm::BitVector PreserveUnits = LiveUnits;
  PreserveUnits.reset(RemovedUnits);

  // Keep only the half of \c VCC that the wavefront size actually makes a
  // condition register. \c luthier::addAppOwnedRegisters seeds liveness
  // with \c SIRegisterInfo::getVCC() precisely so that a wave32 target
  // claims \c $vcc_lo and not the 64-bit pair; the unit coalescing below
  // would undo that, because it widens a chosen register to the widest
  // super-register whose units are all still preserved, and nothing else
  // here removes \c $vcc_hi 's unit. The result is a
  // <tt>COPY $vcc</tt> save whose high half is never defined at the
  // payload entry, which the register coalescer rejects as
  // "Use not jointly dominated by defs".
  if (const llvm::MCRegister WaveVCC = TargetST.getRegisterInfo()->getVCC();
      WaveVCC != llvm::AMDGPU::VCC) {
    llvm::BitVector WaveVCCUnits(TargetTRI.getNumRegUnits());
    for (llvm::MCRegUnit U : TargetTRI.regunits(WaveVCC))
      WaveVCCUnits.set(static_cast<unsigned>(U));
    for (llvm::MCRegUnit U :
         TargetTRI.regunits(llvm::MCRegister(llvm::AMDGPU::VCC)))
      if (!WaveVCCUnits.test(static_cast<unsigned>(U)))
        PreserveUnits.reset(static_cast<unsigned>(U));
  }

  llvm::SmallVector<llvm::MCPhysReg, 16> Preserve;
  while (PreserveUnits.any()) {
    int UnitIdx = PreserveUnits.find_first();
    llvm::MCRegUnitRootIterator Roots(static_cast<llvm::MCRegUnit>(UnitIdx),
                                      &TargetTRI);
    if (!Roots.isValid()) {
      PreserveUnits.reset(static_cast<unsigned>(UnitIdx));
      continue;
    }
    llvm::MCPhysReg Chosen = *Roots;
    const llvm::TargetRegisterClass *ChosenRC =
        TargetTRI.getMinimalPhysRegClass(Chosen);
    unsigned ChosenBits =
        ChosenRC ? TargetTRI.getRegSizeInBits(*ChosenRC) : 0;
    for (llvm::MCPhysReg Super : TargetTRI.superregs(Chosen)) {
      const llvm::TargetRegisterClass *SuperRC =
          TargetTRI.getMinimalPhysRegClass(Super);
      if (!SuperRC)
        continue;
      unsigned SuperBits = TargetTRI.getRegSizeInBits(*SuperRC);
      if (SuperBits > 64 || SuperBits <= ChosenBits)
        continue;
      bool AllInPreserve = true;
      for (llvm::MCRegUnit U : TargetTRI.regunits(Super)) {
        if (!PreserveUnits.test(static_cast<unsigned>(U))) {
          AllInPreserve = false;
          break;
        }
      }
      if (AllInPreserve) {
        Chosen = Super;
        ChosenBits = SuperBits;
      }
    }
    for (llvm::MCRegUnit U : TargetTRI.regunits(Chosen))
      PreserveUnits.reset(static_cast<unsigned>(U));

    // Skip frame-owned regs (PSB, FLAT_SCR, payload SP/FP): their
    // save/restore is delegated to InjectedPayloadPEIPass.
    if (FrameOwnedRegs.contains(Chosen))
      continue;
    // \c EXEC is never preserved here: \c InjectedPayloadPEIPass and the
    // intrinsic lowering own it outright. \c XNACK_MASK has no meaningful
    // save/restore as an opaque value.
    if (TargetTRI.regsOverlap(Chosen, llvm::AMDGPU::EXEC) ||
        TargetTRI.regsOverlap(Chosen, llvm::AMDGPU::XNACK_MASK))
      continue;
    // Only preserve flat scratch if the target doesn't have architected flat
    // scratch.
    if (TargetST.hasArchitectedFlatScratch() &&
        TargetTRI.regsOverlap(Chosen, llvm::AMDGPU::FLAT_SCR))
      continue;
    Preserve.push_back(Chosen);
  }

  LLVM_DEBUG({
    luthier::dbgs() << "  payload " << PayloadMF.getName() << " reads={";
    for (llvm::MCRegister R : SideEffects.reads())
      luthier::dbgs() << " " << llvm::printReg(R, &TargetTRI);
    luthier::dbgs() << " } writes={";
    for (llvm::MCRegister R : SideEffects.writes())
      luthier::dbgs() << " " << llvm::printReg(R, &TargetTRI);
    luthier::dbgs() << " }\n    preserve={";
    for (llvm::MCPhysReg R : Preserve)
      luthier::dbgs() << " " << llvm::printReg(R, &TargetTRI);
    luthier::dbgs() << " }\n";
  });
  return Preserve;
}

namespace {

/// Emits <tt>%VReg = COPY $PhysReg</tt> (or the reverse, if \p Restore )
/// before \p Pt .
void emitPreserveCopy(llvm::MachineBasicBlock &MBB,
                      llvm::MachineBasicBlock::iterator Pt,
                      const llvm::TargetInstrInfo &TII,
                      llvm::MCRegister ExecReg, llvm::MCPhysReg PhysReg,
                      llvm::Register VReg, bool Restore,
                      bool UnderFlippedExec) {
  auto MIB =
      llvm::BuildMI(MBB, Pt, llvm::DebugLoc(), TII.get(llvm::AMDGPU::COPY));
  if (Restore)
    MIB.addReg(PhysReg, llvm::RegState::Define).addReg(VReg);
  else
    MIB.addReg(VReg, llvm::RegState::Define).addReg(PhysReg);
  // A generic \c COPY carries no \c EXEC operand until it is expanded
  // to a \c V_MOV_B32_e32 after register allocation, so nothing would
  // otherwise stop the pre-RA scheduler from hoisting the complement
  // copy above the \c S_NOT that set up its mask. Spell the
  // dependency out.
  if (UnderFlippedExec)
    MIB.addReg(ExecReg, llvm::RegState::Implicit);
}

} // namespace

InjectedPayloadPreservedRegs emitInjectedPayloadPreserveSaves(
    llvm::MachineFunction &PayloadMF, llvm::MachineBasicBlock &EntryMBB,
    llvm::MachineBasicBlock::iterator InsertPt,
    llvm::ArrayRef<llvm::MCPhysReg> Preserve) {
  const auto &ST = PayloadMF.getSubtarget<llvm::GCNSubtarget>();
  const llvm::SIInstrInfo &TII = *ST.getInstrInfo();
  const llvm::SIRegisterInfo &TRI = *ST.getRegisterInfo();
  llvm::MachineRegisterInfo &MRI = PayloadMF.getRegInfo();
  const llvm::MCRegister ExecReg = TRI.getExec();

  // A payload marked \c ExecuteSingleLaneAttribute runs with
  // <tt>EXEC = 1</tt>. A plain <tt>%save = COPY $vgprN</tt> is \c EXEC
  // -masked, so it would only capture lane 0 and the payload's clobber of
  // lanes 1..63 would leak back to the app. Such registers therefore need
  // whole-wave preservation: save under the current mask, flip \c EXEC ,
  // save the complement, flip back — the same idiom
  // \c VGPRStateValueArrayStorage::handOffSVA uses for the \c VGPR0 courier.
  // Only the mask being *identical* at save and restore matters, not what
  // it is.
  const bool IsSingleLanePayload =
      PayloadMF.getFunction().hasFnAttribute(ExecuteSingleLaneAttribute);

  InjectedPayloadPreservedRegs Saved;
  // Phase 1: validate each candidate and allocate its save vreg(s).
  for (llvm::MCPhysReg PhysReg : Preserve) {
    const llvm::TargetRegisterClass *RC = TRI.getPhysRegBaseClass(PhysReg);
    if (!RC) {
      LLVM_DEBUG(luthier::dbgs() << "  skipping "
                                 << llvm::printReg(PhysReg, &TRI)
                                 << ": no reg class\n");
      continue;
    }
    const llvm::TargetRegisterClass *CrossCopyRC = TRI.getCrossCopyRegClass(RC);
    // A non-allocatable cross-copy class means the target has no way to
    // materialize this reg into a vreg. VCC / SCC do NOT hit this branch on
    // AMDGPU: SIRegisterInfo::getCrossCopyRegClass returns SReg_32 for SCC and
    // passes VCC through as SReg_64, both of which are allocatable.
    if (!CrossCopyRC || !CrossCopyRC->isAllocatable()) {
      LLVM_DEBUG(luthier::dbgs()
                 << "  skipping " << llvm::printReg(PhysReg, &TRI)
                 << ": no allocatable cross-copy class\n");
      continue;
    }
    // A register is lane-partitioned only if it is a vector one; SGPRs /
    // VCC / SCC hold a single wave-uniform value that a plain COPY captures
    // regardless of \c EXEC .
    const bool IsWholeWave =
        IsSingleLanePayload && (llvm::SIRegisterInfo::hasVGPRs(RC) ||
                                llvm::SIRegisterInfo::hasAGPRs(RC));
    Saved.AnyWholeWave |= IsWholeWave;
    // The entry block has no predecessors, so its live-in list is what
    // defines the application's value of the register at the copy.
    if (!EntryMBB.isLiveIn(PhysReg))
      EntryMBB.addLiveIn(PhysReg);
    Saved.Regs.push_back({PhysReg, MRI.createVirtualRegister(CrossCopyRC),
                          IsWholeWave ? MRI.createVirtualRegister(CrossCopyRC)
                                      : llvm::Register(),
                          IsWholeWave});
  }
  EntryMBB.sortUniqueLiveIns();

  // Phase 2: emit the copies. \c $scc is not saved here: it has to be the
  // very last register copied in the entry block, so the caller saves it
  // with \c emitInjectedPayloadPreserveSCCSave once everything else in the
  // entry block has been emitted.
  for (const auto &P : Saved.Regs)
    if (P.PhysReg != llvm::AMDGPU::SCC)
      emitPreserveCopy(EntryMBB, InsertPt, TII, ExecReg, P.PhysReg,
                       P.ActiveSaveVReg, /*Restore=*/false,
                       /*UnderFlippedExec=*/false);
  if (Saved.AnyWholeWave) {
    emitExecMaskFlip(EntryMBB, InsertPt);
    for (const auto &P : Saved.Regs)
      if (P.IsWholeWave)
        emitPreserveCopy(EntryMBB, InsertPt, TII, ExecReg, P.PhysReg,
                         P.InactiveSaveVReg, /*Restore=*/false,
                         /*UnderFlippedExec=*/true);
    emitExecMaskFlip(EntryMBB, InsertPt);
  }
  return Saved;
}

void emitInjectedPayloadPreserveSCCSave(
    llvm::MachineFunction &PayloadMF, llvm::MachineBasicBlock &EntryMBB,
    llvm::MachineBasicBlock::iterator InsertPt,
    const InjectedPayloadPreservedRegs &Saved) {
  const auto &ST = PayloadMF.getSubtarget<llvm::GCNSubtarget>();
  const llvm::SIInstrInfo &TII = *ST.getInstrInfo();
  const llvm::MCRegister ExecReg = ST.getRegisterInfo()->getExec();
  for (const auto &P : Saved.Regs)
    if (P.PhysReg == llvm::AMDGPU::SCC)
      emitPreserveCopy(EntryMBB, InsertPt, TII, ExecReg, P.PhysReg,
                       P.ActiveSaveVReg, /*Restore=*/false,
                       /*UnderFlippedExec=*/false);
}

void emitInjectedPayloadPreserveRestores(
    llvm::MachineFunction &PayloadMF, llvm::MachineBasicBlock &MBB,
    llvm::MachineBasicBlock::iterator InsertPt,
    const InjectedPayloadPreservedRegs &Saved) {
  if (Saved.Regs.empty())
    return;
  const auto &ST = PayloadMF.getSubtarget<llvm::GCNSubtarget>();
  const llvm::SIInstrInfo &TII = *ST.getInstrInfo();
  const llvm::MCRegister ExecReg = ST.getRegisterInfo()->getExec();
  const llvm::MachineBasicBlock::iterator Term = MBB.getFirstTerminator();

  if (Saved.AnyWholeWave) {
    emitExecMaskFlip(MBB, InsertPt);
    for (const auto &P : Saved.Regs)
      if (P.IsWholeWave)
        emitPreserveCopy(MBB, InsertPt, TII, ExecReg, P.PhysReg,
                         P.InactiveSaveVReg, /*Restore=*/true,
                         /*UnderFlippedExec=*/true);
    emitExecMaskFlip(MBB, InsertPt);
  }
  // \c $scc is restored before every other register, mirroring the entry
  // block, and after the flips that clobber it.
  auto emitRestore = [&](const InjectedPayloadPreservedRegs::Reg &P) {
    emitPreserveCopy(MBB, InsertPt, TII, ExecReg, P.PhysReg, P.ActiveSaveVReg,
                     /*Restore=*/true, /*UnderFlippedExec=*/false);
    // Add implicit use of $physreg on the terminator so the live-out is
    // visible to RA.
    if (Term != MBB.end())
      Term->addOperand(PayloadMF,
                       llvm::MachineOperand::CreateReg(
                           P.PhysReg, /*isDef=*/false, /*isImp=*/true));
  };
  for (const auto &P : Saved.Regs)
    if (P.PhysReg == llvm::AMDGPU::SCC)
      emitRestore(P);
  for (const auto &P : Saved.Regs)
    if (P.PhysReg != llvm::AMDGPU::SCC)
      emitRestore(P);
}

} // namespace luthier
