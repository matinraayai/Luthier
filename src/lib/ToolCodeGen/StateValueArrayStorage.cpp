//===-- StateValueArrayStorage.cpp ----------------------------------------===//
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
/// Implement different storage mechanisms for the state value array.
//===----------------------------------------------------------------------===//
#include "luthier/ToolCodeGen/StateValueArrayStorage.h"
#include "luthier/Common/ErrorCheck.h"
#include "luthier/Common/GenericLuthierError.h"
#include "luthier/ToolCodeGen/MIRConvenience.h"
#include "luthier/ToolCodeGen/StateValueArraySpecs.h"
#include <GCNSubtarget.h>
#include <SIRegisterInfo.h>
#include <array>
#include <llvm/ADT/STLExtras.h>
#include <llvm/CodeGen/MachineBasicBlock.h>
#include <llvm/CodeGen/MachineFunction.h>
#include <llvm/CodeGen/MachineInstr.h>
#include <llvm/CodeGen/MachineInstrBuilder.h>
#include <llvm/Support/ErrorHandling.h>

namespace luthier {

int StateValueArrayStorage::getNumVGPRsUsed(StorageKind Kind) {
  switch (Kind) {
  case SVS_SINGLE_VGPR:
    return 1;
  case SVS_TWO_AGPRs:
  default:
    return 0;
  }
}

int StateValueArrayStorage::getNumAGPRsUsed(StorageKind Kind) {
  switch (Kind) {
  case SVS_TWO_AGPRs:
    return 2;
  case SVS_SINGLE_VGPR:
  default:
    return 0;
  }
}

int StateValueArrayStorage::getNumSGPRsUsed(StorageKind Kind) {
  switch (Kind) {
  case SVS_SINGLE_VGPR:
  case SVS_TWO_AGPRs:
  default:
    return 0;
  }
}

bool StateValueArrayStorage::isSupportedOnSubTarget(
    StorageKind Kind, const llvm::GCNSubtarget &ST) {
  switch (Kind) {
  case SVS_TWO_AGPRs:
    return ST.hasMAIInsts();
  case SVS_SINGLE_VGPR:
    return true;
  default:
    llvm_unreachable("Unsupported svs kind");
  }
}

llvm::Expected<std::unique_ptr<StateValueArrayStorage>>
StateValueArrayStorage::createSVAStorage(
    llvm::ArrayRef<llvm::MCRegister> VGPRs,
    llvm::ArrayRef<llvm::MCRegister> AGPRs,
    StateValueArrayStorage::StorageKind Scheme) {
  switch (Scheme) {
  case SVS_SINGLE_VGPR:
    LUTHIER_RETURN_ON_ERROR(LUTHIER_GENERIC_ERROR_CHECK(
        VGPRs.size() >= 1,
        "Insufficient number of VGPRs for single VGPR SVA storage."));
    return std::make_unique<VGPRStateValueArrayStorage>(VGPRs[0]);
  case SVS_TWO_AGPRs:
    LUTHIER_RETURN_ON_ERROR(LUTHIER_GENERIC_ERROR_CHECK(
        AGPRs.size() >= 2,
        "Insufficient number of AGPRs for two AGPR SVA storage."));
    return std::make_unique<TwoAGPRValueStorage>(AGPRs[0], AGPRs[1]);
  }
  llvm_unreachable("Invalid SVA storage Enum value.");
}

bool VGPRStateValueArrayStorage::operator==(
    const StateValueArrayStorage &LHS) const {
  if (auto *LHSCast = llvm::dyn_cast<VGPRStateValueArrayStorage>(&LHS)) {
    return this->StorageVGPR == LHSCast->StorageVGPR;
  } else
    return false;
}

void TwoAGPRValueStorage::emitCodeToLoadSVA(llvm::MachineInstr &MI,
                                            llvm::MCRegister DestVGPR) const {
  (void)createSCCSafeSequenceOfMIs(
      MI, [&](llvm::MachineBasicBlock &InsertionPointMBB,
              const llvm::TargetInstrInfo &TII) {
        // Spill the Dest VGPR in the active lanes to the temp AGPR
        emitMoveFromVGPRToAGPR(InsertionPointMBB.end(), DestVGPR, TempAGPR);
        // Copy the state value from AGPR to the dest VGPR in the active lanes
        emitMoveFromAGPRToVGPR(InsertionPointMBB.end(), StorageAGPR, DestVGPR,
                               false);
        // Flip the exec mask
        emitExecMaskFlip(InsertionPointMBB.end());
        // Spill the Dest VGPR in the remaining non-active lanes to the temp
        // AGPR
        emitMoveFromVGPRToAGPR(InsertionPointMBB.end(), DestVGPR, TempAGPR);
        // Copy the state value from AGPR to the dest VGPR in the active lanes
        emitMoveFromAGPRToVGPR(InsertionPointMBB.end(), StorageAGPR, DestVGPR,
                               true);
        // Flip the exec mask to its original value
        emitExecMaskFlip(InsertionPointMBB.end());
      });
}

void TwoAGPRValueStorage::emitCodeToStoreSVA(llvm::MachineInstr &MI,
                                             llvm::MCRegister SrcVGPR) const {
  (void)createSCCSafeSequenceOfMIs(MI, [&](llvm::MachineBasicBlock
                                               &InsertionPointMBB,
                                           const llvm::TargetInstrInfo &TII) {
    // Spill the Src VGPR in the active lanes to the storage AGPR
    emitMoveFromVGPRToAGPR(InsertionPointMBB.end(), SrcVGPR, StorageAGPR, true);
    // Restore the temp AGPR contents into the src VGPR in the active lanes
    emitMoveFromAGPRToVGPR(InsertionPointMBB.end(), TempAGPR, SrcVGPR, false);
    // Flip the exec mask
    emitExecMaskFlip(InsertionPointMBB.end());
    // Spill the Src VGPR in the inactive lanes to the storage AGPR
    emitMoveFromVGPRToAGPR(InsertionPointMBB.end(), SrcVGPR, StorageAGPR, true);
    // Restore the temp AGPR contents into the src VGPR in the active lanes
    emitMoveFromAGPRToVGPR(InsertionPointMBB.end(), TempAGPR, SrcVGPR, true);
    // Flip the exec mask to its original value
    emitExecMaskFlip(InsertionPointMBB.end());
  });
}

bool TwoAGPRValueStorage::operator==(const StateValueArrayStorage &LHS) const {
  if (auto *LHSCast = llvm::dyn_cast<TwoAGPRValueStorage>(&LHS)) {
    return (this->StorageAGPR == LHSCast->StorageAGPR) &&
           (this->TempAGPR == LHSCast->TempAGPR);
  } else
    return false;
}

static constexpr llvm::MCPhysReg LongJumpSpillCourierVGPR = llvm::AMDGPU::VGPR0;

uint8_t StateValueArrayStorage::getLongJumpSpillLane(unsigned Idx) {
  assert(Idx < MaxLongJumpSpillSGPRs && "went over long jump spill lane max");
  return StateValueArraySpecs::getRsrcBufferSpillLane() + Idx;
}

void StateValueArrayStorage::addLongJumpSpillLiveIns(
    llvm::MachineBasicBlock &MBB, llvm::MCRegister Courier) const {
  llvm::SmallVector<llvm::MCRegister, 4> StorageRegs;
  getAllStorageRegisters(StorageRegs);
  for (llvm::MCRegister R : StorageRegs)
    if (!MBB.isLiveIn(R))
      MBB.addLiveIn(R);
  if (Courier && !MBB.isLiveIn(Courier))
    MBB.addLiveIn(Courier);
}

/// A throwaway \c S_NOP at \p InsertPt to hang the save sequence off.
///
/// \c emitCodeToLoadSVA / \c emitCodeToStoreSVA take a \c MachineInstr& , and
/// on every scheme but \c SVS_SINGLE_VGPR they split \p MBB , which
/// invalidates a bare iterator. A real MI reference survives the split, so
/// anchoring all three steps on one placeholder keeps them in source order.
/// Same trick \c TargetModuleBranchRelaxation uses on its reload side.
static llvm::MachineInstr *
createLongJumpSpillAnchor(llvm::MachineBasicBlock &MBB,
                          llvm::MachineBasicBlock::iterator InsertPt) {
  const auto &TII = *MBB.getParent()->getSubtarget().getInstrInfo();
  return llvm::BuildMI(MBB, InsertPt, llvm::DebugLoc(),
                       TII.get(llvm::AMDGPU::S_NOP))
      .addImm(0)
      .getInstr();
}

static void checkLongJumpSpillSGPRs(llvm::ArrayRef<llvm::MCRegister> SGPRs) {
  if (SGPRs.empty() ||
      SGPRs.size() > StateValueArrayStorage::MaxLongJumpSpillSGPRs)
    llvm::report_fatal_error(
        "Long-jump SGPR save takes between 1 and " +
            llvm::Twine(StateValueArrayStorage::MaxLongJumpSpillSGPRs) +
            " SGPRs, got " + llvm::Twine(SGPRs.size()),
        /*GenCrashDiag=*/false);
}

/// \c V_WRITELANE_B32 each of \p SGPRs into its lane of \p Courier , before
/// \p InsertPt . Ignores \c EXEC , so it is correct no matter which lanes are
/// on at the borrow site.
static void emitSGPRsToSVALanes(llvm::MachineBasicBlock::iterator InsertPt,
                                llvm::MCRegister Courier,
                                llvm::ArrayRef<llvm::MCRegister> SGPRs,
                                const StateValueArraySpecs &Specs) {
  checkLongJumpSpillSGPRs(SGPRs);
  for (const auto &[Idx, SGPR] : llvm::enumerate(SGPRs))
    emitMoveFromSGPRToVGPRLane(
        InsertPt, SGPR, Courier,
        StateValueArrayStorage::getLongJumpSpillLane(Idx),
        /*KillSource=*/false);
}

/// MBB-appending overload --- see \c emitSGPRsToSVALanes .
static void emitSGPRsToSVALanes(llvm::MachineBasicBlock &MBB,
                                llvm::MCRegister Courier,
                                llvm::ArrayRef<llvm::MCRegister> SGPRs,
                                const StateValueArraySpecs &Specs) {
  checkLongJumpSpillSGPRs(SGPRs);
  for (const auto &[Idx, SGPR] : llvm::enumerate(SGPRs))
    emitMoveFromSGPRToVGPRLane(
        MBB, SGPR, Courier,
        StateValueArrayStorage::getLongJumpSpillLane(Idx),
        /*KillSource=*/false);
}

/// \c V_READLANE_B32 each of \p SGPRs back out of its lane of \p Courier ,
/// before \p InsertPt .
static void emitSVALanesToSGPRs(llvm::MachineBasicBlock::iterator InsertPt,
                                llvm::MCRegister Courier,
                                llvm::ArrayRef<llvm::MCRegister> SGPRs,
                                const StateValueArraySpecs &Specs) {
  checkLongJumpSpillSGPRs(SGPRs);
  for (const auto &[Idx, SGPR] : llvm::enumerate(SGPRs))
    emitMoveFromVGPRLaneToSGPR(
        InsertPt, Courier, SGPR,
        StateValueArrayStorage::getLongJumpSpillLane(Idx),
        /*KillSource=*/false);
}

/// MBB-appending overload --- see \c emitSVALanesToSGPRs .
static void emitSVALanesToSGPRs(llvm::MachineBasicBlock &MBB,
                                llvm::MCRegister Courier,
                                llvm::ArrayRef<llvm::MCRegister> SGPRs,
                                const StateValueArraySpecs &Specs) {
  checkLongJumpSpillSGPRs(SGPRs);
  for (const auto &[Idx, SGPR] : llvm::enumerate(SGPRs))
    emitMoveFromVGPRLaneToSGPR(
        MBB, Courier, SGPR,
        StateValueArrayStorage::getLongJumpSpillLane(Idx),
        /*KillSource=*/false);
}

//=== SVS_SINGLE_VGPR =========================================================

void VGPRStateValueArrayStorage::emitLongJumpSGPRSpill(
    llvm::MachineBasicBlock &MBB, llvm::MachineBasicBlock::iterator InsertPt,
    llvm::ArrayRef<llvm::MCRegister> SGPRs,
    const StateValueArraySpecs &Specs) const {
  // The SVA is already sitting in a VGPR we own, so the lanes are writable in
  // place: no courier, no round trip through storage, and no block split.
  addLongJumpSpillLiveIns(MBB, /*Courier=*/{});
  if (InsertPt == MBB.end())
    emitSGPRsToSVALanes(MBB, StorageVGPR, SGPRs, Specs);
  else
    emitSGPRsToSVALanes(InsertPt, StorageVGPR, SGPRs, Specs);
}

void VGPRStateValueArrayStorage::emitLongJumpSGPRRestore(
    llvm::MachineBasicBlock &MBB, llvm::MachineBasicBlock::iterator InsertPt,
    llvm::ArrayRef<llvm::MCRegister> SGPRs,
    const StateValueArraySpecs &Specs) const {
  addLongJumpSpillLiveIns(MBB, /*Courier=*/{});
  if (InsertPt == MBB.end())
    emitSVALanesToSGPRs(MBB, StorageVGPR, SGPRs, Specs);
  else
    emitSVALanesToSGPRs(InsertPt, StorageVGPR, SGPRs, Specs);
}

//=== SVS_TWO_AGPRs ===========================================================

void TwoAGPRValueStorage::emitLongJumpSGPRSpill(
    llvm::MachineBasicBlock &MBB, llvm::MachineBasicBlock::iterator InsertPt,
    llvm::ArrayRef<llvm::MCRegister> SGPRs,
    const StateValueArraySpecs &Specs) const {
  // The SVA lives in StorageAGPR, which this subtarget cannot use as a vector
  // operand, so the lanes are only reachable through a VGPR. emitCodeToLoadSVA
  // parks the courier's app value in TempAGPR on both EXEC halves and brings
  // StorageAGPR into it; emitCodeToStoreSVA reverses both.
  addLongJumpSpillLiveIns(MBB, LongJumpSpillCourierVGPR);
  llvm::MachineInstr *Anchor = createLongJumpSpillAnchor(MBB, InsertPt);
  emitCodeToLoadSVA(*Anchor, LongJumpSpillCourierVGPR);
  emitSGPRsToSVALanes(Anchor->getIterator(), LongJumpSpillCourierVGPR, SGPRs,
                      Specs);
  emitCodeToStoreSVA(*Anchor, LongJumpSpillCourierVGPR);
  Anchor->eraseFromParent();
}

void TwoAGPRValueStorage::emitLongJumpSGPRRestore(
    llvm::MachineBasicBlock &MBB, llvm::MachineBasicBlock::iterator InsertPt,
    llvm::ArrayRef<llvm::MCRegister> SGPRs,
    const StateValueArraySpecs &Specs) const {
  addLongJumpSpillLiveIns(MBB, LongJumpSpillCourierVGPR);
  llvm::MachineInstr *Anchor = createLongJumpSpillAnchor(MBB, InsertPt);
  emitCodeToLoadSVA(*Anchor, LongJumpSpillCourierVGPR);
  emitSVALanesToSGPRs(Anchor->getIterator(), LongJumpSpillCourierVGPR, SGPRs,
                      Specs);
  emitCodeToStoreSVA(*Anchor, LongJumpSpillCourierVGPR);
  Anchor->eraseFromParent();
}

void getSupportedSVAStorageList(
    const llvm::GCNSubtarget &ST,
    llvm::SmallVectorImpl<StateValueArrayStorage::StorageKind>
        &SupportedStorageKinds) {
  for (auto SK : {StateValueArrayStorage::SVS_SINGLE_VGPR,
                  StateValueArrayStorage::SVS_TWO_AGPRs}) {
    if (StateValueArrayStorage::isSupportedOnSubTarget(SK, ST))
      SupportedStorageKinds.push_back(SK);
  }
}

} // namespace luthier