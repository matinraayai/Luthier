//===-- StateValueArrayStorage.h --------------------------------*- C++ -*-===//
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
/// Describes different storages for the state value array.
//===----------------------------------------------------------------------===//
#ifndef LUTHIER_TOOL_CODE_GEN_STATE_VALUE_ARRAY_STORAGE_H
#define LUTHIER_TOOL_CODE_GEN_STATE_VALUE_ARRAY_STORAGE_H
#include <llvm/CodeGen/SlotIndexes.h>

namespace llvm {
class GCNSubtarget;
}

namespace luthier {

class StateValueArraySpecs;

/// \brief Contains information on the scheme used for storing the state
/// value array as well as the way to load/store the state value array into/from
/// its destination WWM VGPR
struct StateValueArrayStorage
    : public std::enable_shared_from_this<StateValueArrayStorage> {
public:
  enum StorageKind {
    /// The state value array is stored in a free VGPR
    SVS_SINGLE_VGPR,
    /// The state value array is stored in an AGPR, with a second free AGPR to
    /// use as a temp spill slot for the app's VGPR. Only applicable to targets
    /// with AGPRs
    SVS_TWO_AGPRs
  };

private:
  const StorageKind Kind;

public:
  /// \returns the scheme kind used for storing and loading the state value
  /// array
  StorageKind getScheme() const { return Kind; }

  /// Constructor
  /// \param Scheme kind of storage and load scheme used for the state value
  /// array
  explicit StateValueArrayStorage(StorageKind Scheme) : Kind(Scheme) {};

  virtual ~StateValueArrayStorage() = default;

  static llvm::Expected<std::unique_ptr<StateValueArrayStorage>>
  createSVAStorage(llvm::ArrayRef<llvm::MCRegister> VGPRs,
                   llvm::ArrayRef<llvm::MCRegister> AGPRs,
                   StateValueArrayStorage::StorageKind Scheme);

  /// \return if the state value array is stored in a V/AGPR, returns the
  /// the \c llvm::MCRegister associated with it; Otherwise, returns zero
  virtual llvm::MCRegister getStateValueStorageReg() const = 0;

  /// \return \c true if the storage requires to be loaded into a VGPR before
  /// being used
  virtual bool requiresLoadAndStoreBeforeUse() const = 0;

  /// Emit a set of instructions before \p MI that loads the state value array
  /// from its storage to the \p DestVGPR
  virtual void emitCodeToLoadSVA(llvm::MachineInstr &MI,
                                 llvm::MCRegister DestVGPR) const = 0;

  /// Emit a set of instructions before \p MI that stores the state value array
  /// from \p SrcVGPR to the storage, and returns \p SrcVGPR 's application
  /// value to it.
  virtual void emitCodeToStoreSVA(llvm::MachineInstr &MI,
                                  llvm::MCRegister SrcVGPR) const = 0;

  virtual bool operator==(const StateValueArrayStorage &LHS) const = 0;

  bool operator!=(const StateValueArrayStorage &LHS) const {
    return !operator==(LHS);
  }

  virtual void getAllStorageRegisters(
      llvm::SmallVectorImpl<llvm::MCRegister> &Regs) const = 0;

  /// Largest number of 32-bit SGPRs \c emitLongJumpSGPRSpill /
  /// \c emitLongJumpSGPRRestore can carry: an \c SReg_64 pair plus the
  /// \c $scc save slot the patch-point call sequence needs when \c $scc is
  /// live across the site.
  static constexpr unsigned MaxLongJumpSpillSGPRs = 3;

  /// \return the SVA lane the \p Idx -th spilled SGPR occupies.
  ///
  /// The long-jump save borrows the three lanes that are only ever live
  /// inside an injected payload's own prologue/epilogue window --- the
  /// stack-pointer spill lane, the frame-pointer spill lane, and the lo half
  /// of the \c EXEC spill lane (see \c InjectedPayloadPEIPass ). At a
  /// target-module patch point or relaxed branch no payload is executing, so
  /// all three hold nothing live.
  static uint8_t getLongJumpSpillLane(unsigned Idx);

  /// Emit code before \p InsertPt that parks \p SGPRs --- between one and
  /// \c MaxLongJumpSpillSGPRs 32-bit SGPRs --- in the state value array,
  /// leaving the registers free for the caller to clobber while it builds a
  /// long jump out of them.
  ///
  /// Every scheme implements this against its own storage: the VGPR scheme
  /// writes the lanes directly, the AGPR schemes shuttle through a courier
  /// VGPR parked in the temp AGPR, and the spilled schemes shuttle through a
  /// courier VGPR parked on the instrumentation stack.
  ///
  /// \param MBB block \p InsertPt belongs to
  /// \param InsertPt where the save is emitted; on every scheme but
  /// \c SVS_SINGLE_VGPR this call splits \p MBB , so iterators into it do
  /// not survive
  /// \param SGPRs the 32-bit SGPRs to save, in lane order
  /// \param Specs the SVA lane layout
  virtual void
  emitLongJumpSGPRSpill(llvm::MachineBasicBlock &MBB,
                        llvm::MachineBasicBlock::iterator InsertPt,
                        llvm::ArrayRef<llvm::MCRegister> SGPRs,
                        const StateValueArraySpecs &Specs) const = 0;

  /// Inverse of \c emitLongJumpSGPRSpill : reload \p SGPRs from their SVA
  /// lanes, releasing the lanes for the next borrower. \p SGPRs must be the
  /// same list, in the same order, that was handed to the matching
  /// \c emitLongJumpSGPRSpill .
  virtual void
  emitLongJumpSGPRRestore(llvm::MachineBasicBlock &MBB,
                          llvm::MachineBasicBlock::iterator InsertPt,
                          llvm::ArrayRef<llvm::MCRegister> SGPRs,
                          const StateValueArraySpecs &Specs) const = 0;

  static int getNumVGPRsUsed(StorageKind Kind);

  /// \return the number of VGPRs used by this storage
  int getNumVGPRsUsed() const { return getNumVGPRsUsed(Kind); };

  static int getNumAGPRsUsed(StorageKind Kind);

  /// \return the number of AGPRs used by this storage
  int getNumAGPRsUsed() const { return getNumAGPRsUsed(Kind); };

  static int getNumSGPRsUsed(StorageKind Kind);

  /// \return the number of SGPRs used by this storage
  int getNumSGPRsUsed() const { return getNumSGPRsUsed(Kind); };

  static bool isSupportedOnSubTarget(StorageKind Kind,
                                     const llvm::GCNSubtarget &ST);

  /// \return \c true if \p ST supports using this storage
  bool isSupportedOnSubTarget(const llvm::GCNSubtarget &ST) const {
    return isSupportedOnSubTarget(Kind, ST);
  }

protected:
  /// Declare this scheme's storage registers, plus \p Courier when it is
  /// non-zero, live-in on \p MBB . The lane moves emitted by
  /// \c emitLongJumpSGPRSpill read the courier as a tied operand and read
  /// the storage registers as addresses, and neither is in the block's
  /// live-in set as the patcher and the branch relaxer seed it.
  void addLongJumpSpillLiveIns(llvm::MachineBasicBlock &MBB,
                               llvm::MCRegister Courier) const;
};

/// \brief describes the state value array when stored in a free VGPR
struct VGPRStateValueArrayStorage : public StateValueArrayStorage {
public:
  llvm::MCRegister StorageVGPR{};

  [[nodiscard]] static bool classof(const StateValueArrayStorage *S) {
    return S->getScheme() == SVS_SINGLE_VGPR;
  }

  /// Constructor
  /// \param StorageVGPR the VGPR where the state value array is stored
  explicit VGPRStateValueArrayStorage(llvm::MCRegister StorageVGPR)
      : StateValueArrayStorage(SVS_SINGLE_VGPR), StorageVGPR(StorageVGPR) {};

  llvm::MCRegister getStateValueStorageReg() const override {
    return StorageVGPR;
  }

  bool operator==(const StateValueArrayStorage &LHS) const override;

  bool requiresLoadAndStoreBeforeUse() const override { return false; }

  void emitCodeToLoadSVA(llvm::MachineInstr &MI,
                         llvm::MCRegister DestVGPR) const override {};

  void emitCodeToStoreSVA(llvm::MachineInstr &MI,
                          llvm::MCRegister SrcVGPR) const override {};

  void emitLongJumpSGPRSpill(llvm::MachineBasicBlock &MBB,
                             llvm::MachineBasicBlock::iterator InsertPt,
                             llvm::ArrayRef<llvm::MCRegister> SGPRs,
                             const StateValueArraySpecs &Specs) const override;

  void
  emitLongJumpSGPRRestore(llvm::MachineBasicBlock &MBB,
                          llvm::MachineBasicBlock::iterator InsertPt,
                          llvm::ArrayRef<llvm::MCRegister> SGPRs,
                          const StateValueArraySpecs &Specs) const override;

  void getAllStorageRegisters(
      llvm::SmallVectorImpl<llvm::MCRegister> &Regs) const override {
    Regs.push_back(StorageVGPR);
  }
};

/// \brief describes the state value array when stored in a single AGPR,
/// with a free AGPR for spilling an app VGPR. Only applicable to targets
/// that don't support AGPRs as operands to vector instructions
struct TwoAGPRValueStorage : public StateValueArrayStorage {
public:
  /// Where the state value is stored
  llvm::MCRegister StorageAGPR{};
  /// A free AGPR used for spilling an application VGPR
  llvm::MCRegister TempAGPR{};

  [[nodiscard]] static bool classof(const StateValueArrayStorage *S) {
    return S->getScheme() == SVS_TWO_AGPRs;
  }

  /// Constructor
  TwoAGPRValueStorage(llvm::MCRegister StorageAGPR, llvm::MCRegister TempAGPR)
      : StorageAGPR(StorageAGPR), TempAGPR(TempAGPR),
        StateValueArrayStorage(SVS_TWO_AGPRs) {};

  llvm::MCRegister getStateValueStorageReg() const override {
    return StorageAGPR;
  }

  bool operator==(const StateValueArrayStorage &LHS) const override;

  bool requiresLoadAndStoreBeforeUse() const override { return true; }

  void emitCodeToLoadSVA(llvm::MachineInstr &MI,
                         llvm::MCRegister DestVGPR) const override;

  void emitCodeToStoreSVA(llvm::MachineInstr &MI,
                          llvm::MCRegister SrcVGPR) const override;

  void emitLongJumpSGPRSpill(llvm::MachineBasicBlock &MBB,
                             llvm::MachineBasicBlock::iterator InsertPt,
                             llvm::ArrayRef<llvm::MCRegister> SGPRs,
                             const StateValueArraySpecs &Specs) const override;

  void
  emitLongJumpSGPRRestore(llvm::MachineBasicBlock &MBB,
                          llvm::MachineBasicBlock::iterator InsertPt,
                          llvm::ArrayRef<llvm::MCRegister> SGPRs,
                          const StateValueArraySpecs &Specs) const override;

  void getAllStorageRegisters(
      llvm::SmallVectorImpl<llvm::MCRegister> &Regs) const override {
    Regs.push_back(StorageAGPR);
    Regs.push_back(TempAGPR);
  }
};

/// \returns the set of storage <tt>SchemeKind</tt>s
/// that are supported on the <tt>ST</tt>. The ordering of schemes indicates
/// their preference, with lower-indexed storage kinds being preferred more
void getSupportedSVAStorageList(
    const llvm::GCNSubtarget &ST,
    llvm::SmallVectorImpl<StateValueArrayStorage::StorageKind>
        &SupportedStorageKinds);

} // namespace luthier

#endif