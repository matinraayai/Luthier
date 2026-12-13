//===-- InjectedPayloadPreserveLiveRegsPass.h -------------------*- C++ -*-===//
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
/// \file InjectedPayloadPreserveLiveRegsPass.h
/// Per-injected-payload preservation of the application registers that are
/// live at the payload's instrumentation point but that the payload neither
/// reads nor writes, so the payload restores them on exit and the target
/// application's state survives the payload's execution.
///
/// This used to be a Prototype-level pass that ran after
/// \c IntrinsicMIRLoweringPass and spliced its own entry block in front of
/// each payload. It is now driven by \c IntrinsicMIRLoweringPass for one
/// payload at a time, inside the entry block that pass creates, so that the
/// preservation copies and the intrinsic lowering's own physical-register
/// copies all read the application's registers in the payload's true entry
/// block.
//===----------------------------------------------------------------------===//
#ifndef LUTHIER_TOOL_CODE_GEN_INJECTED_PAYLOAD_PRESERVE_LIVE_REGS_PASS_H
#define LUTHIER_TOOL_CODE_GEN_INJECTED_PAYLOAD_PRESERVE_LIVE_REGS_PASS_H
#include <llvm/ADT/ArrayRef.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/CodeGen/MachineBasicBlock.h>
#include <llvm/CodeGen/Register.h>
#include <llvm/MC/MCRegister.h>

namespace llvm {
class LivePhysRegs;
class MachineFunction;
class MachineInstr;
} // namespace llvm

namespace luthier {

class InjectedPayloadSideEffects;

/// Computes the application registers the injected payload \p PayloadMF must
/// preserve: the registers in \p LiveAtPatchPoint (the registers live out of
/// the payload's \p PatchPoint , on either lane partition), minus the
/// registers the payload reads or writes according to \p SideEffects , minus
/// \p Excluded (registers whose app value the caller already carries across
/// the payload itself), minus registers the payload cannot write, the
/// frame-owned registers \c InjectedPayloadPEIPass preserves, and the
/// architectural registers that are never preserved (\c EXEC ,
/// \c XNACK_MASK , architected flat scratch). Registers are coalesced into
/// the widest super-registers of at most 64 bits whose units are all
/// preserved.
llvm::SmallVector<llvm::MCPhysReg, 16> computeInjectedPayloadPreservedRegs(
    const llvm::MachineFunction &PayloadMF,
    const llvm::MachineInstr &PatchPoint,
    const llvm::LivePhysRegs &LiveAtPatchPoint,
    const InjectedPayloadSideEffects &SideEffects,
    llvm::ArrayRef<llvm::MCRegister> Excluded);

/// The virtual registers the application's values of the preserved registers
/// of one injected payload are saved into.
struct InjectedPayloadPreservedRegs {
  struct Reg {
    llvm::MCPhysReg PhysReg;
    /// Holds the lanes live under \c EXEC at the save/restore points.
    llvm::Register ActiveSaveVReg;
    /// Holds the complement; only valid when \c IsWholeWave .
    llvm::Register InactiveSaveVReg;
    /// Vector register of a single-lane payload, saved and restored for the
    /// whole wave with an \c EXEC flip pair around the complement copy.
    bool IsWholeWave;
  };
  llvm::SmallVector<Reg, 16> Regs;
  bool AnyWholeWave{false};
};

/// Saves the application's values of \p Preserve into virtual registers
/// before \p InsertPt in \p EntryMBB , the payload's entry block, marking
/// them live-ins of it. The \c EXEC mask in effect at \p InsertPt must be the
/// same as the one in effect where \c emitInjectedPayloadPreserveRestores
/// later puts the restores. \c $scc is not saved: it must be the very last
/// register copied in the entry block, see
/// \c emitInjectedPayloadPreserveSCCSave .
InjectedPayloadPreservedRegs emitInjectedPayloadPreserveSaves(
    llvm::MachineFunction &PayloadMF, llvm::MachineBasicBlock &EntryMBB,
    llvm::MachineBasicBlock::iterator InsertPt,
    llvm::ArrayRef<llvm::MCPhysReg> Preserve);

/// Saves the application's value of \c $scc , if it is one of the preserved
/// registers, before \p InsertPt in \p EntryMBB . Must be emitted after every
/// other copy in the entry block.
void emitInjectedPayloadPreserveSCCSave(
    llvm::MachineFunction &PayloadMF, llvm::MachineBasicBlock &EntryMBB,
    llvm::MachineBasicBlock::iterator InsertPt,
    const InjectedPayloadPreservedRegs &Saved);

/// Restores the registers saved by \c emitInjectedPayloadPreserveSaves before
/// \p InsertPt in the return block \p MBB , and adds an implicit use of each
/// of them to the block's first terminator so they are live out of the
/// payload.
void emitInjectedPayloadPreserveRestores(
    llvm::MachineFunction &PayloadMF, llvm::MachineBasicBlock &MBB,
    llvm::MachineBasicBlock::iterator InsertPt,
    const InjectedPayloadPreservedRegs &Saved);

} // namespace luthier

#endif
