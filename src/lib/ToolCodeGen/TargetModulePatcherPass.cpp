//===-- TargetModulePatcherPass.cpp -----------------------------*- C++ -*-===//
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
/// Implements the \c TargetModulePatcherPass class.
//===----------------------------------------------------------------------===//
#include "luthier/ToolCodeGen/TargetModulePatcherPass.h"
#include "luthier/Common/ErrorCheck.h"
#include "luthier/Common/GenericLuthierError.h"
#include "luthier/LLVM/streams.h"
#include "luthier/ToolCodeGen/FunctionAnnotations.h"
#include "luthier/ToolCodeGen/IPPredicatedCFG.h"
#include "luthier/ToolCodeGen/IPPredicatedLivenessPass.h"
#include "luthier/ToolCodeGen/InjectedPayloadAndInstPointAnalysis.h"
#include "luthier/ToolCodeGen/InjectedPayloadSideEffectsAnalysis.h"
#include <MCTargetDesc/AMDGPUMCExpr.h>
#include "luthier/ToolCodeGen/MIRConvenience.h"
#include "luthier/ToolCodeGen/Prototype.h"
#include "luthier/ToolCodeGen/SVStorageAndLoadLocations.h"
#include "luthier/ToolCodeGen/StateValueArraySpecs.h"
#include "luthier/ToolCodeGen/StateValueArrayStorage.h"
#include "luthier/ToolCodeGen/TargetModuleBranchRelaxation.h"
#include "luthier/ToolCodeGen/TargetRegisterBudget.h"
#include <AMDGPU.h>
#include <AMDGPUTargetMachine.h>
#include <GCNSubtarget.h>
#include <SIInstrInfo.h>
#include <SIMachineFunctionInfo.h>
#include <llvm/CodeGen/LivePhysRegs.h>
#include <llvm/CodeGen/MachineBasicBlock.h>
#include <llvm/CodeGen/MachineFrameInfo.h>
#include <llvm/CodeGen/MachineFunction.h>
#include <llvm/CodeGen/MachineFunctionAnalysis.h>
#include <llvm/CodeGen/MachineModuleInfo.h>
#include <llvm/CodeGen/MachinePassManager.h>
#include <llvm/CodeGen/SlotIndexes.h>
#include <llvm/CodeGen/TargetInstrInfo.h>
#include <llvm/CodeGen/TargetRegisterInfo.h>
#include <llvm/CodeGen/TargetSubtargetInfo.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/GlobalAlias.h>
#include <llvm/IR/GlobalIFunc.h>
#include <llvm/IR/GlobalVariable.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/PassManager.h>
#include <llvm/Linker/Linker.h>
#include <llvm/MC/MCContext.h>
#include <llvm/MC/MCExpr.h>
#include <llvm/MC/MCSymbol.h>
#include <llvm/Support/CommandLine.h>
#include <llvm/Support/Debug.h>
#include <llvm/Support/FormatVariadic.h>
#include <llvm/Transforms/Utils/Cloning.h>
#include <llvm/Transforms/Utils/ValueMapper.h>
#include <array>

#undef DEBUG_TYPE
#define DEBUG_TYPE "luthier-target-module-patcher"

namespace luthier {

namespace {

/// Byte layout of the extended kernel argument buffer the instrumented
/// kernel is launched with (see the \c extended_kernarg_abi section of
/// \c InstrumentedKernelLoaderAndLauncher.h ):
///   \verbatim
///   [0 , 8 ) original app kernarg ptr                    (u64)
///   [8 , 24) instrumentation stack V# of the queue       (4 x u32)
///   [24, 28) per-wavefront instrumentation stack size    (u32, bytes)
///   [28, 36) original dispatch packet ptr                (u64)
///   [40, ..) instrumentation implicit (hidden) arguments
///   \endverbatim
/// The first 36 bytes are the kernel's single explicit argument; the hidden
/// arguments follow at the 8-byte aligned offset after it.
struct ExtendedKernargABI {
  static constexpr unsigned AppKernargPtrOffset = 0;
  static constexpr unsigned InstrStackVSharpOffset = 8;
  static constexpr unsigned PerWaveInstrStackSizeOffset = 24;
  static constexpr unsigned OrigDispatchPtrOffset = 28;
  static constexpr unsigned ExplicitPrefixSize = 36;
  static constexpr unsigned ImplicitArgsOffset = 40;
  static_assert(ImplicitArgsOffset == (ExplicitPrefixSize + 7) / 8 * 8,
                "hidden args start at the 8-byte aligned end of the prefix");

  /// Offsets into the (COV5) hidden argument block.
  static constexpr unsigned HiddenBlockCountXOffset = 0;
  static constexpr unsigned HiddenBlockCountYOffset = 4;
  /// \c hidden_group_size_x (u16), immediately followed by
  /// \c hidden_group_size_y (u16) and \c hidden_group_size_z (u16).
  static constexpr unsigned HiddenGroupSizeXOffset = 12;
};

/// Access-injection tag + explicit-instantiation trick that lets us reach
/// through \c GCNUserSGPRUsageInfo's private data members. The private
/// booleans are set once, in the ctor, from function attributes and there is
/// no public setter to flip them afterwards. We need them flipped from a
/// mid-pipeline pass, so we form pointer-to-members inside an explicit
/// instantiation of \c PrivateAccessor: forming a member pointer inside an
/// explicit instantiation bypasses access checks (per
/// [temp.spec]), and the friend declaration then hoists a namespace-scope
/// \c get(Tag) that returns the member pointer for anyone to use.
template <typename Tag, typename Tag::MemberT M> struct PrivateAccessor {
  friend typename Tag::MemberT get(Tag) { return M; }
};

struct FlatScratchInitTag {
  using MemberT = bool llvm::GCNUserSGPRUsageInfo::*;
  friend MemberT get(FlatScratchInitTag);
};
template struct PrivateAccessor<FlatScratchInitTag,
                                &llvm::GCNUserSGPRUsageInfo::FlatScratchInit>;

struct PrivateSegmentBufferTag {
  using MemberT = bool llvm::GCNUserSGPRUsageInfo::*;
  friend MemberT get(PrivateSegmentBufferTag);
};
template struct PrivateAccessor<
    PrivateSegmentBufferTag, &llvm::GCNUserSGPRUsageInfo::PrivateSegmentBuffer>;

struct KernargSegmentPtrTag {
  using MemberT = bool llvm::GCNUserSGPRUsageInfo::*;
  friend MemberT get(KernargSegmentPtrTag);
};
template struct PrivateAccessor<KernargSegmentPtrTag,
                                &llvm::GCNUserSGPRUsageInfo::KernargSegmentPtr>;

struct QueuePtrTag {
  using MemberT = bool llvm::GCNUserSGPRUsageInfo::*;
  friend MemberT get(QueuePtrTag);
};
template struct PrivateAccessor<QueuePtrTag,
                                &llvm::GCNUserSGPRUsageInfo::QueuePtr>;

/// \c MachineFrameInfo has no setter for its var-sized-objects flag;
/// \c stripInstrumentationFrameObjects needs to clear it so a dynamically
/// sized instrumentation frame doesn't make the original kernel's stack
/// dynamic.
struct HasVarSizedObjectsTag {
  using MemberT = bool llvm::MachineFrameInfo::*;
  friend MemberT get(HasVarSizedObjectsTag);
};
template struct PrivateAccessor<HasVarSizedObjectsTag,
                                &llvm::MachineFrameInfo::HasVarSizedObjects>;

/// Reaches the \c std::unique_ptr the \c MachineFunctionAnalysis result owns,
/// so a \c MachineFunction can be handed from one \c FunctionAnalysisManager
/// to another intact rather than deep-copied.
///
/// Deep-copying is not equivalent: a \c MachineFunction's target-specific
/// \c MachineFunctionInfo (\c SIMachineFunctionInfo on AMDGPU) carries state
/// that only exists after \c SIISelLowering::LowerFormalArguments has run —
/// most importantly the user-SGPR allocation counter behind
/// \c getNumUserSGPRs(). A destination \c MachineFunction built by
/// \c MachineFunctionAnalysis::run gets a fresh \c SIMachineFunctionInfo whose
/// \c has* flags are re-derived from the \c Function's attributes but whose
/// counters start at zero, and nothing replays the allocation. The asm printer
/// then emits a kernel descriptor whose \c kernel_code_properties advertise
/// preloaded dispatch/queue/kernarg/dispatch-id SGPRs while
/// \c compute_pgm_rsrc2.USER_SGPR_COUNT reads 0, so the hardware preloads no
/// user SGPRs at all and the kernel starts with a garbage kernarg pointer.
struct MFAnalysisResultMFTag {
  using MemberT =
      std::unique_ptr<llvm::MachineFunction> llvm::MachineFunctionAnalysis::
          Result::*;
  friend MemberT get(MFAnalysisResultMFTag);
};
template struct PrivateAccessor<MFAnalysisResultMFTag,
                                &llvm::MachineFunctionAnalysis::Result::MF>;

struct PrivateSegmentSizeTag {
  using MemberT = bool llvm::GCNUserSGPRUsageInfo::*;
  friend MemberT get(PrivateSegmentSizeTag);
};
template struct PrivateAccessor<
    PrivateSegmentSizeTag, &llvm::GCNUserSGPRUsageInfo::PrivateSegmentSize>;

struct DispatchPtrTag {
  using MemberT = bool llvm::GCNUserSGPRUsageInfo::*;
  friend MemberT get(DispatchPtrTag);
};
template struct PrivateAccessor<DispatchPtrTag,
                                &llvm::GCNUserSGPRUsageInfo::DispatchPtr>;

struct DispatchIDTag {
  using MemberT = bool llvm::GCNUserSGPRUsageInfo::*;
  friend MemberT get(DispatchIDTag);
};
template struct PrivateAccessor<DispatchIDTag,
                                &llvm::GCNUserSGPRUsageInfo::DispatchID>;

struct ImplicitBufferPtrTag {
  using MemberT = bool llvm::GCNUserSGPRUsageInfo::*;
  friend MemberT get(ImplicitBufferPtrTag);
};
template struct PrivateAccessor<ImplicitBufferPtrTag,
                                &llvm::GCNUserSGPRUsageInfo::ImplicitBufferPtr>;

struct NumUsedUserSGPRsTag {
  using MemberT = unsigned llvm::GCNUserSGPRUsageInfo::*;
  friend MemberT get(NumUsedUserSGPRsTag);
};
template struct PrivateAccessor<NumUsedUserSGPRsTag,
                                &llvm::GCNUserSGPRUsageInfo::NumUsedUserSGPRs>;

struct NumKernargPreloadSGPRsTag {
  using MemberT = unsigned llvm::GCNUserSGPRUsageInfo::*;
  friend MemberT get(NumKernargPreloadSGPRsTag);
};
template struct PrivateAccessor<
    NumKernargPreloadSGPRsTag,
    &llvm::GCNUserSGPRUsageInfo::NumKernargPreloadSGPRs>;

// The MFI's add{PrivateSegmentBuffer,FlatScratchInit} routines call
// getNextUserSGPR, which asserts NumSystemSGPRs == 0. By the time we run
// (post-codegen, pre-AsmPrinter), system SGPRs have already been added. We
// temporarily zero NumSystemSGPRs across the add* call and restore afterward.
struct NumSystemSGPRsTag {
  using MemberT = unsigned llvm::SIMachineFunctionInfo::*;
  friend MemberT get(NumSystemSGPRsTag);
};
template struct PrivateAccessor<NumSystemSGPRsTag,
                                &llvm::SIMachineFunctionInfo::NumSystemSGPRs>;

struct SIMFI_NumUserSGPRsTag {
  using MemberT = unsigned llvm::SIMachineFunctionInfo::*;
  friend MemberT get(SIMFI_NumUserSGPRsTag);
};
template struct PrivateAccessor<SIMFI_NumUserSGPRsTag,
                                &llvm::SIMachineFunctionInfo::NumUserSGPRs>;

// Reach into \c llvm::AnalysisManager<Function>'s private results storage
// so we can splice a cached \c MachineFunctionAnalysis::Result from the
// IModule's FAM into the target module's FAM without deep-cloning the
// underlying \c MachineFunction. See \c movePayloadMFIntoTarget below.
//
// The two private members we need (declared at
// \c llvm/IR/PassManager.h:576,580):
//   * \c AnalysisResultLists — \c DenseMap<Function*, ResultListT>, where
//     \c ResultListT is a \c SmallVector<..., 8> of
//     \c pair<AnalysisKey*, ResultConceptT::unique_ptr>.
//   * \c AnalysisResults — \c DenseMap<pair<AnalysisKey*, Function*>,
//     ResultConceptT*>, pointing at the heap-allocated result owned by the
//     above list.
//
// The \c ResultConceptT template argument set (Function + FAM's public
// nested \c Invalidator class) is spelled out here because both the
// \c AnalysisResultListT / \c AnalysisResultListMapT / \c AnalysisResultMapT
// typedefs are private inside \c AnalysisManager. Keeping these local
// aliases in sync with LLVM's PassManager.h is a maintenance edge — if
// the upstream layout ever changes, this whole helper needs revisiting.
using FAM = llvm::FunctionAnalysisManager;
using FAMResultConceptT =
    llvm::detail::AnalysisResultConcept<llvm::Function, FAM::Invalidator>;
using FAMResultListT =
    llvm::SmallVector<std::pair<llvm::AnalysisKey *,
                                FAMResultConceptT::unique_ptr>,
                      8>;
using FAMResultListMapT = llvm::DenseMap<llvm::Function *, FAMResultListT>;
using FAMResultMapT =
    llvm::DenseMap<std::pair<llvm::AnalysisKey *, llvm::Function *>,
                   FAMResultConceptT *>;

struct FAMResultListsTag {
  using MemberT = FAMResultListMapT FAM::*;
  friend MemberT get(FAMResultListsTag);
};
template struct PrivateAccessor<FAMResultListsTag, &FAM::AnalysisResultLists>;

struct FAMResultsTag {
  using MemberT = FAMResultMapT FAM::*;
  friend MemberT get(FAMResultsTag);
};
template struct PrivateAccessor<FAMResultsTag, &FAM::AnalysisResults>;

/// Private field accessor for the \c GCNUserSGPRUsageInfo::NumUsedUserSGPRsTag
/// field.
unsigned getNumUsedUserSGPRs(const llvm::GCNUserSGPRUsageInfo &Info) {
  return Info.*get(NumUsedUserSGPRsTag{});
}

/// Force \c GCNUserSGPRUsageInfo::FlatScratchInit true. AMDGPUAsmPrinter
/// reads that flag to decide the KD's
/// \c KERNEL_CODE_PROPERTY_ENABLE_SGPR_FLAT_SCRATCH_INIT bit, so flipping it
/// here is what makes hardware actually preload FS_INIT on the instrumented
/// dispatch. \c NumUsedUserSGPRs is bumped to keep the two counters
/// consistent with what the ctor would have set on first pass.
void forceFlatScratchInit(llvm::GCNUserSGPRUsageInfo &Info) {
  if (Info.hasFlatScratchInit())
    return;
  Info.*get(FlatScratchInitTag{}) = true;
  Info.*get(NumUsedUserSGPRsTag{}) +=
      llvm::GCNUserSGPRUsageInfo::getNumUserSGPRForField(
          llvm::GCNUserSGPRUsageInfo::FlatScratchInitID);
}

/// Same as \c forceFlatScratchInit for PRIVATE_SEGMENT_BUFFER.
void forcePrivateSegmentBuffer(llvm::GCNUserSGPRUsageInfo &Info) {
  if (Info.hasPrivateSegmentBuffer())
    return;
  Info.*get(PrivateSegmentBufferTag{}) = true;
  Info.*get(NumUsedUserSGPRsTag{}) +=
      llvm::GCNUserSGPRUsageInfo::getNumUserSGPRForField(
          llvm::GCNUserSGPRUsageInfo::PrivateSegmentBufferID);
}

/// Same as \c forceFlatScratchInit for KERNARG_SEGMENT_PTR.
void forceKernargSegmentPtr(llvm::GCNUserSGPRUsageInfo &Info) {
  if (Info.hasKernargSegmentPtr())
    return;
  Info.*get(KernargSegmentPtrTag{}) = true;
  Info.*get(NumUsedUserSGPRsTag{}) +=
      llvm::GCNUserSGPRUsageInfo::getNumUserSGPRForField(
          llvm::GCNUserSGPRUsageInfo::KernargSegmentPtrID);
}

/// Same as \c forceFlatScratchInit for QUEUE_PTR. Enables the queue-ptr
/// preload SGPR pair on the instrumented kernel so the AMDGPUAsmPrinter
/// emits the corresponding \c ENABLE_SGPR_QUEUE_PTR bit and the
/// hidden_queue_ptr kernarg metadata record.
void forceQueuePtr(llvm::GCNUserSGPRUsageInfo &Info) {
  if (Info.hasQueuePtr())
    return;
  Info.*get(QueuePtrTag{}) = true;
  Info.*get(NumUsedUserSGPRsTag{}) +=
      llvm::GCNUserSGPRUsageInfo::getNumUserSGPRForField(
          llvm::GCNUserSGPRUsageInfo::QueuePtrID);
}

/// Same as \c forceFlatScratchInit for PRIVATE_SEGMENT_SIZE. Enables the
/// preload of the per-wave private-segment-size scalar (a single 32-bit
/// SGPR) so \c AMDGPUAsmPrinter emits the corresponding
/// \c ENABLE_SGPR_PRIVATE_SEGMENT_SIZE bit and the runtime provisions
/// the SGPR with the total per-wave scratch size at dispatch time.
void forcePrivateSegmentSize(llvm::GCNUserSGPRUsageInfo &Info) {
  if (Info.hasPrivateSegmentSize())
    return;
  Info.*get(PrivateSegmentSizeTag{}) = true;
  Info.*get(NumUsedUserSGPRsTag{}) +=
      llvm::GCNUserSGPRUsageInfo::getNumUserSGPRForField(
          llvm::GCNUserSGPRUsageInfo::PrivateSegmentSizeID);
}

/// Same as \c forceFlatScratchInit for DISPATCH_PTR.
void forceDispatchPtr(llvm::GCNUserSGPRUsageInfo &Info) {
  if (Info.hasDispatchPtr())
    return;
  Info.*get(DispatchPtrTag{}) = true;
  Info.*get(NumUsedUserSGPRsTag{}) +=
      llvm::GCNUserSGPRUsageInfo::getNumUserSGPRForField(
          llvm::GCNUserSGPRUsageInfo::DispatchPtrID);
}

/// Same as \c forceFlatScratchInit for DISPATCH_ID.
void forceDispatchID(llvm::GCNUserSGPRUsageInfo &Info) {
  if (Info.hasDispatchID())
    return;
  Info.*get(DispatchIDTag{}) = true;
  Info.*get(NumUsedUserSGPRsTag{}) +=
      llvm::GCNUserSGPRUsageInfo::getNumUserSGPRForField(
          llvm::GCNUserSGPRUsageInfo::DispatchIdID);
}

/// Same as \c forceFlatScratchInit for IMPLICIT_BUFFER_PTR.
void forceImplicitBufferPtr(llvm::GCNUserSGPRUsageInfo &Info) {
  if (Info.hasImplicitBufferPtr())
    return;
  Info.*get(ImplicitBufferPtrTag{}) = true;
  Info.*get(NumUsedUserSGPRsTag{}) +=
      llvm::GCNUserSGPRUsageInfo::getNumUserSGPRForField(
          llvm::GCNUserSGPRUsageInfo::ImplicitBufferPtrID);
}

/// For a given user-SGPR preload, the pair of (flag-flip helper,
/// \c SIMachineFunctionInfo add method) needed to force-enable it.
/// Returns a pair of null functions for preloads that aren't user
/// SGPRs (system SGPRs, preloaded VGPRs, spilled values) — the caller
/// falls through and dispatches those separately.
static std::pair<void (*)(llvm::GCNUserSGPRUsageInfo &),
                 llvm::Register (llvm::SIMachineFunctionInfo::*)(
                     const llvm::SIRegisterInfo &)>
userSGPRPreloadForceOps(llvm::AMDGPUFunctionArgInfo::PreloadedValue PV) {
  using AMDPV = llvm::AMDGPUFunctionArgInfo;
  switch (PV) {
  case AMDPV::PRIVATE_SEGMENT_BUFFER:
    return {&forcePrivateSegmentBuffer,
            &llvm::SIMachineFunctionInfo::addPrivateSegmentBuffer};
  case AMDPV::DISPATCH_PTR:
    return {&forceDispatchPtr, &llvm::SIMachineFunctionInfo::addDispatchPtr};
  case AMDPV::QUEUE_PTR:
    return {&forceQueuePtr, &llvm::SIMachineFunctionInfo::addQueuePtr};
  case AMDPV::KERNARG_SEGMENT_PTR:
    return {&forceKernargSegmentPtr,
            &llvm::SIMachineFunctionInfo::addKernargSegmentPtr};
  case AMDPV::DISPATCH_ID:
    return {&forceDispatchID, &llvm::SIMachineFunctionInfo::addDispatchID};
  case AMDPV::FLAT_SCRATCH_INIT:
    return {&forceFlatScratchInit,
            &llvm::SIMachineFunctionInfo::addFlatScratchInit};
  case AMDPV::PRIVATE_SEGMENT_SIZE:
    return {&forcePrivateSegmentSize,
            &llvm::SIMachineFunctionInfo::addPrivateSegmentSize};
  case AMDPV::IMPLICIT_BUFFER_PTR:
    return {&forceImplicitBufferPtr,
            &llvm::SIMachineFunctionInfo::addImplicitBufferPtr};
  default:
    return {nullptr, nullptr};
  }
}

/// Every AMDGPU \c PreloadedValue the aggregator knows how to clear and
/// re-materialize. Used both for the pre-clear snapshot in
/// \c emitInitialEntryKernelSetup and for the deterministic iteration
/// order that \c forceEnableRequestedUserSGPRPreloads walks when adding
/// preloads back and when reporting \c NewPositions to the caller.
static constexpr llvm::AMDGPUFunctionArgInfo::PreloadedValue
    AllPreloadedValues[] = {
        llvm::AMDGPUFunctionArgInfo::PRIVATE_SEGMENT_BUFFER,
        llvm::AMDGPUFunctionArgInfo::DISPATCH_PTR,
        llvm::AMDGPUFunctionArgInfo::QUEUE_PTR,
        llvm::AMDGPUFunctionArgInfo::KERNARG_SEGMENT_PTR,
        llvm::AMDGPUFunctionArgInfo::DISPATCH_ID,
        llvm::AMDGPUFunctionArgInfo::FLAT_SCRATCH_INIT,
        llvm::AMDGPUFunctionArgInfo::WORKGROUP_ID_X,
        llvm::AMDGPUFunctionArgInfo::WORKGROUP_ID_Y,
        llvm::AMDGPUFunctionArgInfo::WORKGROUP_ID_Z,
        llvm::AMDGPUFunctionArgInfo::PRIVATE_SEGMENT_WAVE_BYTE_OFFSET,
        llvm::AMDGPUFunctionArgInfo::IMPLICIT_BUFFER_PTR,
        llvm::AMDGPUFunctionArgInfo::IMPLICIT_ARG_PTR,
        llvm::AMDGPUFunctionArgInfo::PRIVATE_SEGMENT_SIZE,
        llvm::AMDGPUFunctionArgInfo::WORKITEM_ID_X,
        llvm::AMDGPUFunctionArgInfo::WORKITEM_ID_Y,
        llvm::AMDGPUFunctionArgInfo::WORKITEM_ID_Z,
    };

/// True if \p PV lives in the user-SGPR block (the SGPRs the HW
/// preloads into \c s[0 .. NumUserSGPRs-1]).
static bool isUserSGPRPreload(llvm::AMDGPUFunctionArgInfo::PreloadedValue PV) {
  using AMDPV = llvm::AMDGPUFunctionArgInfo;
  switch (PV) {
  case AMDPV::PRIVATE_SEGMENT_BUFFER:
  case AMDPV::DISPATCH_PTR:
  case AMDPV::QUEUE_PTR:
  case AMDPV::KERNARG_SEGMENT_PTR:
  case AMDPV::DISPATCH_ID:
  case AMDPV::FLAT_SCRATCH_INIT:
  case AMDPV::IMPLICIT_BUFFER_PTR:
  case AMDPV::PRIVATE_SEGMENT_SIZE:
    return true;
  default:
    return false;
  }
}

/// Result of \c forceEnableRequestedUserSGPRPreloads. \c NewPositions
/// records the physreg each enabled \c PreloadedValue landed on after
/// the aggregator cleared and re-added everything in the union of
/// (instrumentation-required, already-preloaded). The caller drives the
/// restore-move loop off of this map instead of re-querying
/// \c SIMFI.getPreloadedReg after the fact. The kernarg-preload anchors
/// and \c KernargPreloadDisabled flag control the two branches of the
/// kernarg handling step (see \c emitInitialEntryKernelSetup).
struct ForceEnableResult {
  llvm::SmallVector<
      std::pair<llvm::AMDGPUFunctionArgInfo::PreloadedValue, llvm::MCRegister>,
      16>
      NewPositions;

  /// The original SGPR range \c [OrigPreloadStartSGPR .. OrigPreloadEndSGPR]
  /// where the app kernel's kernarg-preload block sat before the
  /// aggregator ran. Zero when \c OrigPreloadLength was 0. Used by the
  /// caller both to emit the \c S_LOAD_DWORD_IMM fallback (writing into
  /// this range) and to emit the S_MOV shuffle when preload stays
  /// enabled.
  llvm::MCRegister OrigPreloadStartSGPR;
  llvm::MCRegister OrigPreloadEndSGPR;

  /// True iff \c ST.hasKernargPreload() is true, \c OrigPreloadLength
  /// was > 0, and either the caller asked for the preload to always be
  /// disabled or the aggregator determined the (new fixed user SGPRs)
  /// + (preload) total exceeded \c ST.getMaxNumUserSGPRs(). The
  /// aggregator has already zeroed \c NumKernargPreloadSGPRs — the
  /// caller must emit the \c S_LOAD_DWORD_IMM fallback.
  bool KernargPreloadDisabled = false;
};

/// Aggregator that collapses the four historical preload force-enable
/// sites (top-level user-SGPR walker, scratch setup,
/// per-SVA inline switch, kernarg-preload ceiling branch) into one
/// pass. Clears every \c ArgDescriptor field on \c SIMFI.ArgInfo, zeros
/// every relevant \c GCNUserSGPRUsageInfo bool + the \c NumUsedUserSGPRs
/// / \c NumUserSGPRs / \c NumSystemSGPRs counters (preserving
/// \c NumKernargPreloadSGPRs), then re-materializes the union of
/// (\p RequiredPreloads, \p PreloadedArgSnapshot) at canonical physreg
/// positions in \c AllPreloadedValues order.
///
/// Ordering guarantees:
///   * All user SGPRs are added first, with \c NumSystemSGPRs == 0
///     (the \c getNextUserSGPR precondition holds trivially post-clear).
///   * The kernarg preload block is either re-applied (bumping
///     \c NumUserSGPRs / \c NumUsedUserSGPRs) or disabled BEFORE any
///     system SGPRs are added, so system SGPRs land at
///     \c s[FixedAfterForce + PreloadLen + N_sys].
///   * System SGPRs (\c WORKGROUP_ID_X/Y/Z, PSWO) are added next.
///   * Preloaded VGPRs (\c WORKITEM_ID_X/Y/Z) are set last.
///
/// \c amdgpu-no-* fn-attrs on \p KernelF are stripped for every
/// PreloadedValue in the union that has such an attr — the
/// AMDGPUAsmPrinter reads those attrs to decide which KD enable-bits
/// and metadata records to emit.
static ForceEnableResult forceEnableRequestedUserSGPRPreloads(
    llvm::SIMachineFunctionInfo &SIMFI, const llvm::GCNSubtarget &ST,
    const llvm::SIRegisterInfo &TRI, llvm::Function &KernelF,
    const llvm::SmallSet<llvm::AMDGPUFunctionArgInfo::PreloadedValue, 16>
        &RequiredPreloads,
    llvm::ArrayRef<std::pair<llvm::AMDGPUFunctionArgInfo::PreloadedValue,
                             llvm::MCRegister>>
        PreloadedArgSnapshot,
    unsigned OrigPreloadLength, bool AlwaysDisableKernargPreload) {
  using AMDPV = llvm::AMDGPUFunctionArgInfo;
  ForceEnableResult FR;

  // 1. Aggregate the union of instrumentation-required preloads and
  //    the app kernel's already-preloaded set.
  llvm::SmallSet<AMDPV::PreloadedValue, 16> Union;
  for (AMDPV::PreloadedValue PV : RequiredPreloads)
    Union.insert(PV);
  for (const auto &[PV, Reg] : PreloadedArgSnapshot)
    Union.insert(PV);

  // 2. Snapshot the preloaded kernarg block anchors BEFORE we mutate
  //    any SIMFI state. The block sits at the tail of the app kernel's
  //    used user SGPRs.
  auto &Info = SIMFI.getUserSGPRInfo();
  const unsigned OrigNumUsedUserSGPRs = getNumUsedUserSGPRs(Info);
  if (OrigPreloadLength > 0 && OrigNumUsedUserSGPRs >= OrigPreloadLength) {
    FR.OrigPreloadStartSGPR = llvm::MCRegister::from(
        llvm::AMDGPU::SGPR0 + OrigNumUsedUserSGPRs - OrigPreloadLength);
    FR.OrigPreloadEndSGPR = llvm::MCRegister::from(
        FR.OrigPreloadStartSGPR.id() + OrigPreloadLength - 1);
  }

  // 3. Clear ArgInfo + SIMFI counters (preserve NumKernargPreloadSGPRs).
  llvm::AMDGPUFunctionArgInfo &ArgInfo = SIMFI.getArgInfo();
  ArgInfo.PrivateSegmentBuffer = llvm::ArgDescriptor{};
  ArgInfo.DispatchPtr = llvm::ArgDescriptor{};
  ArgInfo.QueuePtr = llvm::ArgDescriptor{};
  ArgInfo.KernargSegmentPtr = llvm::ArgDescriptor{};
  ArgInfo.DispatchID = llvm::ArgDescriptor{};
  ArgInfo.FlatScratchInit = llvm::ArgDescriptor{};
  ArgInfo.PrivateSegmentSize = llvm::ArgDescriptor{};
  ArgInfo.ImplicitBufferPtr = llvm::ArgDescriptor{};
  ArgInfo.WorkGroupIDX = llvm::ArgDescriptor{};
  ArgInfo.WorkGroupIDY = llvm::ArgDescriptor{};
  ArgInfo.WorkGroupIDZ = llvm::ArgDescriptor{};
  ArgInfo.WorkGroupInfo = llvm::ArgDescriptor{};
  ArgInfo.PrivateSegmentWaveByteOffset = llvm::ArgDescriptor{};
  ArgInfo.WorkItemIDX = llvm::ArgDescriptor{};
  ArgInfo.WorkItemIDY = llvm::ArgDescriptor{};
  ArgInfo.WorkItemIDZ = llvm::ArgDescriptor{};
  ArgInfo.ImplicitArgPtr = llvm::ArgDescriptor{};

  Info.*get(PrivateSegmentBufferTag{}) = false;
  Info.*get(DispatchPtrTag{}) = false;
  Info.*get(QueuePtrTag{}) = false;
  Info.*get(KernargSegmentPtrTag{}) = false;
  Info.*get(DispatchIDTag{}) = false;
  Info.*get(FlatScratchInitTag{}) = false;
  Info.*get(PrivateSegmentSizeTag{}) = false;
  Info.*get(ImplicitBufferPtrTag{}) = false;
  Info.*get(NumUsedUserSGPRsTag{}) = 0;
  SIMFI.*get(SIMFI_NumUserSGPRsTag{}) = 0;
  SIMFI.*get(NumSystemSGPRsTag{}) = 0;

  // 4. Strip amdgpu-no-* fn-attrs on \p KernelF for anything in the
  //    Union whose enablement is gated by such an attr. Metadata-only
  //    attrs (e.g. amdgpu-no-implicitarg-ptr) are left to the
  //    kernarg-buffer expansion step.
  for (AMDPV::PreloadedValue PV : AllPreloadedValues) {
    if (!Union.contains(PV))
      continue;
    switch (PV) {
    case AMDPV::DISPATCH_PTR:
      KernelF.removeFnAttr("amdgpu-no-dispatch-ptr");
      break;
    case AMDPV::DISPATCH_ID:
      KernelF.removeFnAttr("amdgpu-no-dispatch-id");
      break;
    case AMDPV::IMPLICIT_BUFFER_PTR:
      KernelF.removeFnAttr("amdgpu-no-implicit-buffer-ptr");
      break;
    case AMDPV::WORKGROUP_ID_X:
      KernelF.removeFnAttr("amdgpu-no-workgroup-id-x");
      KernelF.removeFnAttr("amdgpu-no-cluster-id-x");
      break;
    case AMDPV::WORKGROUP_ID_Y:
      KernelF.removeFnAttr("amdgpu-no-workgroup-id-y");
      KernelF.removeFnAttr("amdgpu-no-cluster-id-y");
      break;
    case AMDPV::WORKGROUP_ID_Z:
      KernelF.removeFnAttr("amdgpu-no-workgroup-id-z");
      KernelF.removeFnAttr("amdgpu-no-cluster-id-z");
      break;
    case AMDPV::WORKITEM_ID_X:
      KernelF.removeFnAttr("amdgpu-no-workitem-id-x");
      break;
    case AMDPV::WORKITEM_ID_Y:
      KernelF.removeFnAttr("amdgpu-no-workitem-id-y");
      break;
    case AMDPV::WORKITEM_ID_Z:
      KernelF.removeFnAttr("amdgpu-no-workitem-id-z");
      break;
    default:
      break;
    }
  }

  // 5a. Re-add all user SGPRs first (canonical AMDGPU sub-order via
  //     \c AllPreloadedValues). The clear guarantees \c NumSystemSGPRs
  //     == 0, so the \c getNextUserSGPR precondition holds and no
  //     save/zero/restore workaround is needed.
  for (AMDPV::PreloadedValue PV : AllPreloadedValues) {
    if (!Union.contains(PV) || !isUserSGPRPreload(PV))
      continue;
    auto [Force, Add] = userSGPRPreloadForceOps(PV);
    if (!Force || !Add)
      continue;
    Force(Info);
    (SIMFI.*Add)(TRI);
  }

  // 6. Kernarg-preload ceiling check. Only meaningful on subtargets
  //    that support kernarg preload and when the app kernel had a
  //    non-empty preload block. If the new fixed-user-SGPR count plus
  //    the original preload length exceeds the HW ceiling, drop the
  //    preload block entirely (\c AMDGPUAsmPrinter will emit
  //    \c kernarg_preload_length=0 in the KD and the caller falls
  //    back to \c S_LOAD_DWORD_IMM). Otherwise, re-apply the block by
  //    bumping the user-SGPR counters — this MUST happen before system
  //    SGPRs are added below so the system SGPRs land at
  //    \c s[FixedAfterForce + OrigPreloadLength ..], matching the KD's
  //    dispatch-time layout.
  //    When \p AlwaysDisableKernargPreload is set the block is dropped
  //    unconditionally.
  if (ST.hasKernargPreload() && OrigPreloadLength > 0) {
    const unsigned NewFixedUserSGPRs = getNumUsedUserSGPRs(Info);
    if (AlwaysDisableKernargPreload ||
        NewFixedUserSGPRs + OrigPreloadLength > ST.getMaxNumUserSGPRs()) {
      Info.*get(NumKernargPreloadSGPRsTag{}) = 0;
      FR.KernargPreloadDisabled = true;
    } else {
      SIMFI.*get(SIMFI_NumUserSGPRsTag{}) += OrigPreloadLength;
      Info.*get(NumUsedUserSGPRsTag{}) += OrigPreloadLength;
    }
  }

  // 5b. Re-add system SGPRs (WorkGroupIDs, PSWO).
  for (AMDPV::PreloadedValue PV : AllPreloadedValues) {
    if (!Union.contains(PV))
      continue;
    switch (PV) {
    case AMDPV::WORKGROUP_ID_X:
      (void)SIMFI.addWorkGroupIDX();
      break;
    case AMDPV::WORKGROUP_ID_Y:
      (void)SIMFI.addWorkGroupIDY();
      break;
    case AMDPV::WORKGROUP_ID_Z:
      (void)SIMFI.addWorkGroupIDZ();
      break;
    case AMDPV::PRIVATE_SEGMENT_WAVE_BYTE_OFFSET:
      (void)SIMFI.addPrivateSegmentWaveByteOffset();
      break;
    default:
      break;
    }
  }

  // 5c. Set preloaded VGPRs (WorkItemIDs). Mirrors the packed-TID mask
  //     branch of the previous inline switch.
  const bool HasPacked = ST.hasFeature(llvm::AMDGPU::FeaturePackedTID);
  for (AMDPV::PreloadedValue PV : AllPreloadedValues) {
    if (!Union.contains(PV))
      continue;
    switch (PV) {
    case AMDPV::WORKITEM_ID_X:
      SIMFI.setWorkItemIDX(llvm::ArgDescriptor::createRegister(
          llvm::AMDGPU::VGPR0, HasPacked ? 0x3ffu : ~0u));
      break;
    case AMDPV::WORKITEM_ID_Y:
      SIMFI.setWorkItemIDY(llvm::ArgDescriptor::createRegister(
          HasPacked ? llvm::AMDGPU::VGPR0 : llvm::AMDGPU::VGPR1,
          HasPacked ? (0x3ffu << 10) : ~0u));
      break;
    case AMDPV::WORKITEM_ID_Z:
      SIMFI.setWorkItemIDZ(llvm::ArgDescriptor::createRegister(
          HasPacked ? llvm::AMDGPU::VGPR0 : llvm::AMDGPU::VGPR2,
          HasPacked ? (0x3ffu << 20) : ~0u));
      break;
    default:
      break;
    }
  }

  // 7. Record NewPositions in \c AllPreloadedValues order.
  for (AMDPV::PreloadedValue PV : AllPreloadedValues) {
    if (!Union.contains(PV))
      continue;
    if (llvm::MCRegister R = SIMFI.getPreloadedReg(PV))
      FR.NewPositions.push_back({PV, R});
  }

  return FR;
}

/// Turn off the kernel-argument preload feature on the instrumented
/// kernel. Zeroes \c NumKernargPreloadSGPRs in \c GCNUserSGPRUsageInfo
/// so \c AMDGPUAsmPrinter emits \c kernarg_preload_length=0 in the KD,
/// and decrements \c SIMachineFunctionInfo::NumUserSGPRs by the
/// original preload length so the KD's user-SGPR count drops back to
/// just the system-user-SGPR count (avoiding a HW-limit violation
/// when the force-enabled system SGPRs plus preload would exceed the
/// 16-user-SGPR ceiling).
void disableKernargPreload(llvm::SIMachineFunctionInfo &MFI,
                           unsigned OrigPreloadLength) {
  MFI.getUserSGPRInfo().*get(NumKernargPreloadSGPRsTag{}) = 0;
  unsigned &NumUserSGPRs = MFI.*get(SIMFI_NumUserSGPRsTag{});
  assert(NumUserSGPRs >= OrigPreloadLength &&
         "NumUserSGPRs must include the preload region we're removing");
  NumUserSGPRs -= OrigPreloadLength;
}

/// Remove every frame object of the instrumentation function \p MF after it
/// has been moved into the target module. Injected payloads and their callees
/// run on the instrumentation stack, a global-memory buffer whose per-wave V#
/// the kernel prologue sets up, so their frames must not count towards the
/// private segment size \c AMDGPUResourceUsageAnalysis derives for the
/// original kernel through the call edges. Frame indices were already
/// eliminated by \c InjectedPayloadPEIPass , so nothing in the MIR references
/// the removed objects.
void stripInstrumentationFrameObjects(llvm::MachineFunction &MF) {
  llvm::MachineFrameInfo &MFI = MF.getFrameInfo();
  for (int FI = MFI.getObjectIndexBegin(), E = MFI.getObjectIndexEnd();
       FI < E; ++FI)
    if (!MFI.isDeadObjectIndex(FI))
      MFI.RemoveStackObject(FI);
  MFI.setStackSize(0);
  MFI.*get(HasVarSizedObjectsTag{}) = false;
  LLVM_DEBUG(luthier::dbgs()
             << "[TargetModulePatcherPass]   stripped frame objects of '"
             << MF.getName() << "'\n");
}

llvm::Error emitCodeToStoreSGPRKernelArg(llvm::MachineInstr &InsertionPoint,
                                         llvm::MCRegister SrcSGPR,
                                         llvm::MCRegister SVSVGPR,
                                         int SpillSlotStart, int NumSlots,
                                         bool KillAfterUse) {
  const auto &TRI = *InsertionPoint.getMF()->getSubtarget().getRegisterInfo();
  const auto &TII = *InsertionPoint.getMF()->getSubtarget().getInstrInfo();
  size_t Size = TRI.getRegSizeInBits(*TRI.getPhysRegBaseClass(SrcSGPR));
  auto &InsertionPointMBB = *InsertionPoint.getParent();
  LLVM_DEBUG(luthier::dbgs()
             << "[TargetModulePatcherPass]     emitCodeToStoreSGPRKernelArg "
                "src="
             << llvm::printReg(SrcSGPR, &TRI)
             << " SVS=" << llvm::printReg(SVSVGPR, &TRI) << " size=" << Size
             << "b slotStart=" << SpillSlotStart << " numSlots=" << NumSlots
             << " kill=" << KillAfterUse << "\n");
  if (Size == 32) {
    LUTHIER_RETURN_ON_ERROR(LUTHIER_GENERIC_ERROR_CHECK(
        NumSlots == 1, "Mismatch between number of SGPRs in the argument and "
                       "save slot lanes."));
    (void)llvm::BuildMI(InsertionPointMBB, InsertionPoint, llvm::DebugLoc(),
                        TII.get(llvm::AMDGPU::V_WRITELANE_B32), SVSVGPR)
        .addReg(SrcSGPR, llvm::getKillRegState(KillAfterUse))
        .addImm(SpillSlotStart)
        .addReg(SVSVGPR);
  } else {
    size_t NumChannels = Size / 32;
    LUTHIER_RETURN_ON_ERROR(LUTHIER_GENERIC_ERROR_CHECK(
        NumSlots == NumChannels,
        "Mismatch between number of SGPRs in the argument and "
        "save slot lanes."));
    for (int i = 0; i < NumSlots; i++) {
      auto SubIdx = llvm::SIRegisterInfo::getSubRegFromChannel(i);
      (void)llvm::BuildMI(InsertionPointMBB, InsertionPoint, llvm::DebugLoc(),
                          TII.get(llvm::AMDGPU::V_WRITELANE_B32), SVSVGPR)
          .addReg(TRI.getSubReg(SrcSGPR, SubIdx),
                  llvm::getKillRegState(KillAfterUse))
          .addImm(SpillSlotStart + i)
          .addReg(SVSVGPR);
    }
  }
  return llvm::Error::success();
}

/// Walk the target MF's per-MBB storage intervals from
/// \c SVStorageAndLoadLocations and emit
/// \c currentSVS.emitCodeToSwitchSVS(MI, nextSVS) at every boundary. This
/// makes the SVA actually migrate between storage schemes across the
/// target's control flow — without this, the load plan exists but the
/// runtime state never matches it.
void emitSVSSwitchesForMF(llvm::MachineFunction &MF,
                          const SVStorageAndLoadLocations &SVLocations,
                          const StateValueArraySpecs &Specs,
                          const llvm::SlotIndexes &SI) {
  LLVM_DEBUG(luthier::dbgs()
             << "[TargetModulePatcherPass]   emitSVSSwitchesForMF "
                "MF='"
             << MF.getName() << "' (" << MF.size() << " MBB(s))\n");
  unsigned SwitchesEmitted = 0;
  for (llvm::MachineBasicBlock &MBB : MF) {
    llvm::ArrayRef<StateValueStorageSegment> Segments =
        SVLocations.getStorageIntervals(MBB);
    if (Segments.size() < 2)
      continue;
    LLVM_DEBUG(luthier::dbgs() << "[TargetModulePatcherPass]     "
                               << llvm::printMBBReference(MBB) << " has "
                               << Segments.size() << " segments\n");
    for (unsigned I = 0, E = Segments.size() - 1; I < E; ++I) {
      const StateValueArrayStorage &Curr = Segments[I].getSVS();
      const StateValueArrayStorage &Next = Segments[I + 1].getSVS();
      if (Curr == Next)
        continue;
      ++SwitchesEmitted;
      // Resolve the boundary slot index → MI inside MBB. The switch
      // must be emitted before the MI at Segments[I+1].begin(); that's
      // where the runtime location of the SVA changes. SlotIndexes maps
      // a slot to its owning MI (or returns null at non-MI slots like
      // block-end), so we use getInstructionFromIndex and fall back to
      // walking forward to the next instruction within MBB.
      llvm::SlotIndex Boundary = Segments[I + 1].begin();
      llvm::MachineInstr *MI = SI.getInstructionFromIndex(Boundary);
      llvm::MachineBasicBlock::iterator InsertPt;
      if (MI && MI->getParent() == &MBB) {
        InsertPt = MI->getIterator();
      } else {
        // No MI is directly anchored at this slot (e.g., the slot
        // corresponds to a block boundary / deleted MI). Fall back to
        // the first terminator so the switch still happens before any
        // control-flow leaves MBB.
        InsertPt = MBB.getFirstTerminator();
        if (InsertPt == MBB.end())
          InsertPt = MBB.end();
      }
      LLVM_DEBUG(luthier::dbgs() << "[TargetModulePatcherPass]       "
                                    "emit SVS switch at segment boundary "
                                 << I << " -> " << (I + 1) << "\n");
      Curr.emitCodeToSwitchSVS(InsertPt, Next, Specs);
    }
  }
  LLVM_DEBUG(luthier::dbgs()
             << "[TargetModulePatcherPass]   emitted " << SwitchesEmitted
             << " within-MBB SVS switch(es) for MF '" << MF.getName() << "'\n");

  // Cross-MBB SVS join reconciliation. The analysis threads a single
  // \c SVS in program-iteration order, so at CFG joins two predecessors
  // may have different tail-SVSes reaching a common successor. Walk
  // every MBB M, and for each predecessor P of M whose tail SVS != M's
  // head SVS, emit \c TailSVS.emitCodeToSwitchSVS(<anchor>, HeadSVS)
  // to migrate the SVA on the P → M edge. Anchor selection:
  //   * If P has one successor (M), emit at P's terminator — the
  //     switch runs on every P → M traversal because P has no other
  //     successors to disturb.
  //   * Else if M has one predecessor (P), emit at M's first MI —
  //     safe because M is only entered via P.
  //   * Else the edge is critical. Split it by creating a fresh MBB
  //     \c Split under P: rewrite P's terminator to reference \c Split
  //     instead of M (or append an explicit S_BRANCH if M was P's
  //     fall-through), route \c Split to M via an unconditional
  //     S_BRANCH, and emit the SVS switch inside \c Split before its
  //     terminator. This preserves the branch's condition while
  //     interposing the switch on that single edge only.
  //
  // Both loops snapshot their targets first because splitting mutates
  // MBB/CFG state (MF's MBB list, M's predecessor list).
  const auto &TII = *MF.getSubtarget().getInstrInfo();
  llvm::SmallVector<llvm::MachineBasicBlock *, 32> MBBSnapshot;
  for (llvm::MachineBasicBlock &MBB : MF)
    MBBSnapshot.push_back(&MBB);
  unsigned CrossMBBJoins = 0;
  unsigned CriticalEdgeSplits = 0;
  for (llvm::MachineBasicBlock *MBBPtr : MBBSnapshot) {
    llvm::MachineBasicBlock &MBB = *MBBPtr;
    auto Segs = SVLocations.getStorageIntervals(MBB);
    if (Segs.empty())
      continue;
    const StateValueArrayStorage &HeadSVS = Segs.front().getSVS();
    llvm::SmallVector<llvm::MachineBasicBlock *, 4> Preds(
        MBB.predecessors().begin(), MBB.predecessors().end());
    for (llvm::MachineBasicBlock *Pred : Preds) {
      auto PredSegs = SVLocations.getStorageIntervals(*Pred);
      if (PredSegs.empty())
        continue;
      const StateValueArrayStorage &TailSVS = PredSegs.back().getSVS();
      if (TailSVS == HeadSVS)
        continue;
      if (Pred->succ_size() == 1) {
        LLVM_DEBUG(luthier::dbgs()
                   << "[TargetModulePatcherPass]     "
                      "cross-MBB SVS reconcile at pred-terminator "
                   << llvm::printMBBReference(*Pred) << " -> "
                   << llvm::printMBBReference(MBB) << "\n");
        TailSVS.emitCodeToSwitchSVS(Pred->getFirstTerminator(), HeadSVS, Specs);
        ++CrossMBBJoins;
      } else if (MBB.pred_size() == 1) {
        LLVM_DEBUG(luthier::dbgs() << "[TargetModulePatcherPass]     "
                                      "cross-MBB SVS reconcile at succ-head "
                                   << llvm::printMBBReference(*Pred) << " -> "
                                   << llvm::printMBBReference(MBB) << "\n");
        TailSVS.emitCodeToSwitchSVS(MBB.begin(), HeadSVS, Specs);
        ++CrossMBBJoins;
      } else {
        // Critical edge: interpose a fresh MBB on the P → M edge.
        auto *Split = MF.CreateMachineBasicBlock();
        MF.insert(MF.end(), Split);
        // Rewrite any explicit reference to M in P's terminators to
        // Split. If M was P's fall-through (no explicit operand),
        // append an unconditional S_BRANCH to Split so control flows
        // into Split whenever P would have fallen through to M.
        bool Rewrote = false;
        for (auto &Term : Pred->terminators()) {
          for (auto &MO : Term.operands()) {
            if (MO.isMBB() && MO.getMBB() == &MBB) {
              MO.setMBB(Split);
              Rewrote = true;
            }
          }
        }
        if (!Rewrote) {
          llvm::BuildMI(*Pred, Pred->end(), llvm::DebugLoc(),
                        TII.get(llvm::AMDGPU::S_BRANCH))
              .addMBB(Split);
        }
        Pred->replaceSuccessor(&MBB, Split);
        Split->addSuccessor(&MBB);
        // Seed Split's liveins with M's expected entry regs plus
        // every storage register the source TailSVS and target
        // HeadSVS touch — the switch code below reads from TailSVS's
        // regs and writes to HeadSVS's regs, so both must be
        // considered live at Split's entry.
        for (const auto &LI : MBB.liveins())
          Split->addLiveIn(LI.PhysReg, LI.LaneMask);
        {
          llvm::SmallVector<llvm::MCRegister, 4> SVSRegs;
          TailSVS.getAllStorageRegisters(SVSRegs);
          HeadSVS.getAllStorageRegisters(SVSRegs);
          for (llvm::MCRegister R : SVSRegs)
            if (!Split->isLiveIn(R))
              Split->addLiveIn(R);
        }
        Split->sortUniqueLiveIns();
        // Emit the SVS switch inside Split, then close with an
        // unconditional branch to M.
        TailSVS.emitCodeToSwitchSVS(Split->end(), HeadSVS, Specs);
        llvm::BuildMI(*Split, Split->end(), llvm::DebugLoc(),
                      TII.get(llvm::AMDGPU::S_BRANCH))
            .addMBB(&MBB);
        LLVM_DEBUG(luthier::dbgs()
                   << "[TargetModulePatcherPass]     "
                      "cross-MBB SVS reconcile via critical-edge split "
                   << llvm::printMBBReference(*Pred) << " -> "
                   << llvm::printMBBReference(*Split) << " -> "
                   << llvm::printMBBReference(MBB) << "\n");
        ++CrossMBBJoins;
        ++CriticalEdgeSplits;
      }
    }
  }
  LLVM_DEBUG(luthier::dbgs()
             << "[TargetModulePatcherPass]   emitted " << CrossMBBJoins
             << " cross-MBB SVS reconciliation(s) (" << CriticalEdgeSplits
             << " via critical-edge split) for MF '" << MF.getName() << "'\n");
}

/// The partial-callgraph V0-courier handoff plan of a single target MF,
/// captured before any patching runs.
///
/// \c SVStorageAndLoadLocations keys its storage intervals on
/// \c MachineBasicBlock pointers, and those keys only cover the MBBs that
/// existed when the analysis ran. Both \c emitSVSSwitchesForMF and the
/// handoff emission itself split MBBs (\c handOffSVA / \c pickOffSVA go
/// through \c createSCCSafeSequenceOfMIs, which calls
/// \c MachineBasicBlock::splitAt), so querying \c SVLoc once patching has
/// begun hands back an empty interval list for every block the patcher
/// created. The sites that need a handoff are therefore resolved up front,
/// while the MBB keys are still valid, and recorded against their
/// \c MachineInstr — instructions are spliced between blocks by the splits
/// rather than recreated, so those pointers stay good.
struct PartialCallgraphSVSHandoffPlan {
  /// SVS live at the entry of a non-kernel MF, or null when this MF needs
  /// no callee-side pickOff.
  const StateValueArrayStorage *PickOffSVS = nullptr;
  /// One hand-off site: the last call / indirect-branch / non-\c S_ENDPGM
  /// return of an MBB that existed before patching.
  struct Site {
    /// The MI the caller-side \c handOffSVA is emitted before.
    llvm::MachineInstr *MI;
    /// The SVS live in the MBB \c MI belongs to.
    const StateValueArrayStorage *SVS;
    /// Whether control comes back to the instruction after \c MI , and a
    /// matching caller-side \c pickOffSVA therefore has to be emitted
    /// there. True for calls; false for returns and indirect branches,
    /// which do not come back.
    bool ReturnsHere;
  };
  llvm::SmallVector<Site, 4> HandOffs;
};

/// Resolve the partial-callgraph V0-courier handoff sites of \p MF into
/// \p Plan:
///
///  1. Fast path — if \c SVLoc reports a single fixed SVS across every
///     target MF, no handoff is needed and \p Plan is left empty. Every
///     function, discovered or not, then finds the SVA in the same place:
///     one that Luthier instrumented reads it out of the storage the fixed
///     scheme names, and one it did not instrument never looks at the SVA
///     at all. There is nothing for \c V0 to shuttle either way, so this
///     does not care whether the CFG came out fully discovered.
///
///  2. Callee side — a device function (non-kernel) receives the SVA in
///     \c V0 from its caller's \c handOffSVA, so record the entry-block
///     SVS that \c pickOffSVA must store it into.
///
///  3. Caller side — every MBB may cross into an unknown callee. Record
///     the last call, indirect-branch or non-\c S_ENDPGM return MI of the
///     block together with the block's SVS, and note whether control comes
///     back to the MI after it — a call needs the matching pick-off there,
///     a return or indirect branch has nowhere to put one.
///
/// Must run before \c emitSVSSwitchesForMF for \p Plan to be meaningful;
/// see \c PartialCallgraphSVSHandoffPlan.
void capturePartialCallgraphSVSHandoffPlan(
    llvm::MachineFunction &MF, const SVStorageAndLoadLocations &SVLoc,
    PartialCallgraphSVSHandoffPlan &Plan) {
  LLVM_DEBUG(luthier::dbgs() << "[TargetModulePatcherPass]   "
                                "capturePartialCallgraphSVSHandoffPlan MF='"
                             << MF.getName() << "'\n");
  if (SVLoc.hasFixedStorageAcrossAllFunctions()) {
    LLVM_DEBUG(luthier::dbgs() << "[TargetModulePatcherPass]     "
                                  "SVS is fixed across all functions; "
                                  "skipping handoff for MF '"
                               << MF.getName() << "'\n");
    return;
  }

  const llvm::Function &F = MF.getFunction();
  // 2. Callee side: record the entry SVS of every device function.
  if (F.getCallingConv() != llvm::CallingConv::AMDGPU_KERNEL && !MF.empty()) {
    llvm::MachineBasicBlock &EntryMBB = MF.front();
    if (!EntryMBB.empty()) {
      auto Segs = SVLoc.getStorageIntervals(EntryMBB);
      assert(!Segs.empty() && "Empty SVStorage Segment");
      Plan.PickOffSVS = &Segs.front().getSVS();
      LLVM_DEBUG(luthier::dbgs() << "[TargetModulePatcherPass]     "
                                    "pickOffSVA planned at entry of device fn '"
                                 << MF.getName() << "'\n");
    }
  }

  // 3. Caller side: record the last call / indirect-branch MI of every MBB
  // along with that MBB's SVS.
  //
  // A return is a hand-off site like any other: the callee spills whatever
  // \c V0 holds at that point — its return value — into the courier slot and
  // puts the SVA in \c V0 for its caller, exactly mirroring the call
  // direction. \c V0 never holds the SVA and the return value at the same
  // time. That only works because the caller pairs every call site with a
  // \c pickOffSVA on the far side of it — \c Site::ReturnsHere marks the
  // sites that get one, and \c emitPartialCallgraphSVSHandoffWraps emits it.
  for (llvm::MachineBasicBlock &MBB : MF) {
    llvm::MachineInstr *TargetMI = nullptr;
    for (auto It = MBB.rbegin(), End = MBB.rend(); It != End; ++It) {
      // \c PATCHPOINT carries \c isCall in its LLVM instruction description,
      // but an instrumentation marker is not an application control transfer
      // and must not be wrapped. The payload it stands for is Luthier's own
      // code, compiled against this MF's SVS, so it already knows where the
      // SVA is and needs nothing couriered to it. Wrapping it is also unsafe
      // in the return direction: a payload is free to clobber \c V0 (it is
      // holding instrumentation state, not an application value, across the
      // injection), and \c pickOffSVA would then copy that garbage into the
      // SVS storage register and lose the state value array for the rest of
      // the function.
      if (It->getOpcode() == llvm::TargetOpcode::PATCHPOINT)
        continue;
      if (It->isCall() || It->isIndirectBranch() ||
          (It->isReturn() && It->getOpcode() != llvm::AMDGPU::S_ENDPGM)) {
        TargetMI = &*It;
        break;
      }
    }
    if (!TargetMI) {
      LLVM_DEBUG(luthier::dbgs()
                 << "[TargetModulePatcherPass]     "
                    "MBB has no call/indirect-branch "
                 << llvm::printMBBReference(MBB) << " (last MI: "
                 << (MBB.empty() ? "<empty>"
                                 : MF.getSubtarget().getInstrInfo()->getName(
                                       MBB.rbegin()->getOpcode()))
                 << "); skipping\n");
      continue;
    }
    auto Segs = SVLoc.getStorageIntervals(MBB);
    assert(!Segs.empty() && "Empty SVStorage Segment");

    Plan.HandOffs.push_back({TargetMI, &Segs.back().getSVS(),
                             TargetMI->isCall()});
    LLVM_DEBUG(luthier::dbgs()
               << "[TargetModulePatcherPass]     "
                  "handOffSVA planned before "
               << MF.getSubtarget().getInstrInfo()->getName(
                      TargetMI->getOpcode())
               << " in " << llvm::printMBBReference(MBB) << " (isCall="
               << TargetMI->isCall() << " isReturn=" << TargetMI->isReturn()
               << " isIndirectBranch=" << TargetMI->isIndirectBranch()
               << " succs=" << MBB.succ_size() << ")\n");
  }
}

/// Emit the partial-callgraph V0-courier handoff of \p MF from the sites
/// \p Plan recorded before patching began.
///
/// Callee side: \c pickOffSVA stores the SVA \c V0 arrived with into the
/// entry-block SVS and restores \c V0's app value from the SVS's emergency
/// slot. Caller side: \c handOffSVA spills \c V0's app value to the SVS's
/// emergency slot and loads the SVA into \c V0, so the callee sees
/// \c V0 == SVA.
///
/// Every call site gets a second, caller-side \c pickOffSVA on the far side
/// of the call, which is the exact mirror of the callee's entry one: the
/// callee hands the SVA back in \c V0 at its return and leaves \c V0's
/// app value — its return value, by then — in the courier slot, so the
/// caller has to run the same two steps to put both back where the
/// application expects them. Without it \c V0 stays loaded with the SVA for
/// the rest of the block and every later application read of \c V0 gets the
/// state value array instead of its own value. The pick-off is also what
/// re-seeds this block's SVS storage register, which the callee is free to
/// have clobbered — it may run a different storage scheme entirely.
void emitPartialCallgraphSVSHandoffWraps(
    llvm::MachineFunction &MF, const PartialCallgraphSVSHandoffPlan &Plan,
    const StateValueArraySpecs &Specs) {
  LLVM_DEBUG(luthier::dbgs() << "[TargetModulePatcherPass]   "
                                "emitPartialCallgraphSVSHandoffWraps MF='"
                             << MF.getName() << "'\n");
  const auto &ST = MF.getSubtarget<llvm::GCNSubtarget>();
  // The pickOff has to dominate everything that could touch V0, so it goes
  // at the current front of the function rather than at whatever MI held
  // that position when the plan was captured — emitSVSSwitchesForMF may
  // have prepended switch code to the entry block since then.
  if (Plan.PickOffSVS && !MF.empty() && !MF.front().empty()) {
    LLVM_DEBUG(luthier::dbgs() << "[TargetModulePatcherPass]     "
                                  "pickOffSVA at entry of device fn '"
                               << MF.getName() << "'\n");
    Plan.PickOffSVS->pickOffSVA(MF.front().front(), Specs, ST);
  }

  const llvm::TargetInstrInfo &TII = *ST.getInstrInfo();
  for (const auto &[TargetMI, BlockSVS, ReturnsHere] : Plan.HandOffs) {
    LLVM_DEBUG(luthier::dbgs() << "[TargetModulePatcherPass]     "
                                  "handOffSVA before call/indirect-branch in "
                               << llvm::printMBBReference(*TargetMI->getParent())
                               << "\n");
    // Resolve the pick-off's anchor before the hand-off runs. Both go
    // through createSCCSafeSequenceOfMIs, which splits the block at its
    // insertion point; the MIs move between blocks but keep their order and
    // their addresses, so a pointer taken here stays the right one.
    llvm::MachineInstr *PickOffAt = nullptr;
    if (ReturnsHere) {
      llvm::MachineBasicBlock &MBB = *TargetMI->getParent();
      auto AfterCall = std::next(TargetMI->getIterator());
      // A call that ends its block has nothing to anchor on. Give it an
      // S_NOP to sit before rather than reaching into the successor: the
      // pick-off has to run on the return path only, and a successor block
      // can be reached from elsewhere too.
      PickOffAt = AfterCall != MBB.end()
                      ? &*AfterCall
                      : llvm::BuildMI(MBB, MBB.end(), llvm::DebugLoc(),
                                      TII.get(llvm::AMDGPU::S_NOP))
                            .addImm(0)
                            .getInstr();
    }
    BlockSVS->handOffSVA(*TargetMI, Specs, ST);
    if (PickOffAt) {
      LLVM_DEBUG(luthier::dbgs()
                 << "[TargetModulePatcherPass]     "
                    "pickOffSVA after call in "
                 << llvm::printMBBReference(*PickOffAt->getParent()) << "\n");
      BlockSVS->pickOffSVA(*PickOffAt, Specs, ST);
    }
  }

  LLVM_DEBUG(luthier::dbgs() << "[TargetModulePatcherPass]   emitted "
                             << Plan.HandOffs.size()
                             << " partial-callgraph SVS "
                             << "handOff(s) for MF '" << MF.getName() << "'\n");
}

/// Scratch registers scavenged at a patchpoint.
///
/// \c Pair is the \c SReg_64 the emitted \c SI_CALL will use as both its
/// return-address destination and its call-target source. \c SCCSave is
/// a 32-bit SGPR reserved for holding \c $scc across the injection when
/// \c $scc is live at the site; it is invalid (default-constructed
/// \c MCRegister) when \c $scc is dead at the site and no save/restore
/// is required. The two are always non-overlapping.
///
/// When \c NeedsSVASpill is set, the site had no dead registers to give and
/// \c Pair / \c SCCSave still hold application values. The patcher then
/// brackets the whole injection with
/// \c StateValueArrayStorage::emitLongJumpSGPRSpill /
/// \c emitLongJumpSGPRRestore against \c SVS , which is the storage scheme
/// live at the site. \c SVS is resolved during scavenging because the
/// \c PATCHPOINT MI it is keyed on is erased before the payload side runs;
/// the pointee is owned by the analysis' \c StateValueStorageSegment and
/// outlives the pass.
struct ScavengedPatchpointRegs {
  llvm::MCRegister Pair;
  llvm::MCRegister SCCSave;
  const StateValueArrayStorage *SVS{};
  bool NeedsSVASpill{};
  /// The target-module function the patch point lives in. Carried across to
  /// the payload side, which needs the *application's* launch budget to
  /// decide what actually holds application state: the payload's own
  /// function carries neither \c luthier-app-num-sgpr nor
  /// \c amdgpu-num-sgpr, so asking it yields the subtarget maximum and
  /// declares every register application-owned.
  const llvm::MachineFunction *TargetMF{};
};

/// \return the 32-bit SGPRs the SVA save has to park for \p Regs , in lane
/// order: the pair's two halves, then the \c $scc save slot when there is
/// one. Matches the ordering \c StateValueArrayStorage::getLongJumpSpillLane
/// assigns lanes in, so spill and restore agree.
static llvm::SmallVector<llvm::MCRegister, 3>
longJumpSpillList(const ScavengedPatchpointRegs &Regs,
                  const llvm::TargetRegisterInfo &TRI) {
  llvm::SmallVector<llvm::MCRegister, 3> Out{
      TRI.getSubReg(Regs.Pair, llvm::AMDGPU::sub0),
      TRI.getSubReg(Regs.Pair, llvm::AMDGPU::sub1)};
  if (Regs.SCCSave)
    Out.push_back(Regs.SCCSave);
  return Out;
}

/// \return the state value array storage in effect at instrumentation point
/// \p MI , or \c nullptr if \p MI is not a recorded instrumentation point.
///
/// This is the identity-keyed lookup every other consumer of the analysis
/// uses at an instrumentation point — \c IntrinsicMIRLoweringPass ,
/// \c InjectedPayloadPEIPass , \c SVAPhysVGPRPinPass , and this pass's own
/// kernel-entry setup all go through \c InstPointSVALoadPlan . The analysis
/// records the storage against the exact \c MachineInstr * that
/// \c InjectedPayloadAndInstPoint hands out, which is the same pointer this
/// pass iterates, so the answer survives everything Phase A does to the
/// surrounding code.
///
/// Deliberately *not* the \c getStorageIntervals + \c SlotIndex range scan:
/// that asks "which segment of this block covers this slot", and by the time
/// patch points are processed neither half of the question is reliable. Phase
/// A manufactures blocks the analysis never saw — the SCC-safe diamonds
/// \c createSCCSafeSequenceOfMIs carves out of every SVS load/store on a
/// non-VGPR scheme, and the critical-edge splits \c emitSVSSwitchesForMF
/// inserts — and a patch point lands in one whenever a switch had to be
/// emitted ahead of it, leaving its block with no segments at all. The slot
/// numbering the surviving segments were built against is stale for the same
/// reason. The interval scan is the right tool for walking whole blocks (it
/// is what \c emitSVSSwitchesForMF and the branch relaxer want); it is the
/// wrong tool for a single known instrumentation point.
static const StateValueArrayStorage *
resolveSVSAtSite(const llvm::MachineInstr &MI,
                 const SVStorageAndLoadLocations &SVLocations) {
  if (const InstPointSVALoadPlan *Plan =
          SVLocations.getStateValueArrayLoadPlanForInstPoint(MI))
    return &Plan->StateValueStorageLocation;
  return nullptr;
}

/// \return \c true if \p Reg carries no application value at the point
/// \p Live has been stepped back to, and instrumentation may take it.
///
/// Mirrors \c llvm::LivePhysRegs::available (\c LivePhysRegs.cpp:141-152 )
/// with one substitution: \c MRI.isReserved becomes
/// \c luthier::isReservedForApp . On a target-module function \c MRI 's
/// reserved set also covers every GPR above the application's allocation cap
/// — precisely the registers scavenging exists to find. This is the same
/// substitution \c TargetModuleScavenger::isReserved makes, for the same
/// reason; taking a register the wave was never launched with is intended.
static bool isDeadAndTakeableAt(const llvm::MachineFunction &MF,
                                const llvm::TargetRegisterInfo &TRI,
                                const llvm::LivePhysRegs &Live,
                                llvm::MCRegister Reg) {
  if (luthier::isReservedForApp(MF, Reg))
    return false;
  if (Live.contains(Reg))
    return false;
  for (llvm::MCRegAliasIterator R(Reg, &TRI, /*IncludeSelf=*/false);
       R.isValid(); ++R)
    if (Live.contains(*R))
      return false;
  return true;
}

/// Pick an \c SReg_64 pair at \p MI that we can hand to the site's
/// \c S_SWAPPC_B64 as both the return-address destination and the
/// call-target source, and — when \c $scc is live at \p MI — additionally
/// pick a 32-bit SGPR to hold \c $scc across the S_GETPC / S_ADD_U32 /
/// S_ADDC_U32 sequence the site expands to (all three of those defs
/// clobber \c $scc, and the S_ADD_U64 gfx12 path does the same).
///
/// Preference order, best first:
///   1. A pair that is dead at \p MI and does not overlap any SVA-storage
///      register at \p MI 's segment. Nothing has to be saved.
///   2. Failing that, any pair that merely does not overlap the SVA storage.
///      It still holds an application value, so \c NeedsSVASpill is set and
///      the caller brackets the injection with the SVS's long-jump save.
///
/// "Dead" is \c isDeadAndTakeableAt : \c LivePhysRegs seeded from the
/// enclosing PMBB's live-outs in \c IPPredicatedLiveness and stepped
/// backward to \p MI ,
/// with \c luthier::isReservedForApp standing in for \c MRI.isReserved so
/// registers above the application's launch budget stay eligible.
///
/// Every scan walks its register class forward, lowest-numbered register
/// first. Note that TableGen appends \c VCC to \c SGPR_64 ( \c SIRegisterInfo.td :
/// <tt>def SGPR_64 : ... (add SGPR_64Regs, VCC)</tt> ), so VCC is the class's
/// *last* member. Walking in reverse therefore offered VCC as the very first
/// candidate, and since \c isReservedForApp only rejects registers
/// \c MRI.isReserved already covers, a dead VCC was accepted — handing the
/// site's \c S_SWAPPC_B64 a return-address/call-target pair that any VALU
/// instruction in the callee implicitly overwrites. Forward order keeps VCC
/// as the last resort it should be.
///
/// SVA-storage overlap is tested with \c TRI.regsOverlap , so a paired
/// candidate whose halves alias an individually-claimed SGPR is rejected.
/// \c SCCSave must additionally not overlap the picked \c Pair.
static llvm::Expected<ScavengedPatchpointRegs>
scavengeSGPRsAtSite(const llvm::MachineInstr &MI,
                    const SVStorageAndLoadLocations &SVLocations,
                    const IPPredicatedCFG &IPCFG,
                    const IPPredicatedLiveness &IPLiveness) {
  const llvm::MachineFunction &MF = *MI.getMF();
  const auto &ST = MF.getSubtarget<llvm::GCNSubtarget>();
  const auto &TRI = *ST.getRegisterInfo();
  const llvm::MachineBasicBlock &MBB = *MI.getParent();

  // Collect the SVA-owned regs active at this MI's segment. A spilled
  // SVS scheme returns up to three SGPRs (FS_hi, FS_lo, instrumentation-
  // stack-pointer); a VGPR-backed scheme returns one VGPR. We disallow
  // paired candidates that overlap any of them.
  ScavengedPatchpointRegs Out;
  Out.TargetMF = &MF;
  llvm::SmallVector<llvm::MCRegister, 4> SVAReserved;
  Out.SVS = resolveSVSAtSite(MI, SVLocations);
  if (Out.SVS)
    Out.SVS->getAllStorageRegisters(SVAReserved);

  // Live-at-MI: start from MBB live-outs and walk backward to \p MI. The
  // live-outs come from the PMBB rather than from the successors' live-ins
  // whenever the IPCFG knows the block: a block whose edges are unresolved
  // (e.g. one ending in the indirect jump into a device function) has no
  // successors to take them from, and only the PMBB's live-out carries the
  // seed liveness puts on such exits.
  llvm::LivePhysRegs Live(TRI);
  if (IPCFG.contains(MBB)) {
    const PredicatedMachineBasicBlock &PMBB = IPCFG.at(MBB);
    for (const llvm::LivePhysRegs *LiveOut :
         {IPLiveness.getPMBBActiveLiveOuts(PMBB),
          IPLiveness.getPMBBInactiveLiveOuts(PMBB)})
      if (LiveOut)
        for (llvm::MCPhysReg R : *LiveOut)
          Live.addReg(R);
  } else {
    Live.addLiveOuts(MBB);
  }
  for (auto It = MBB.rbegin(); It != MBB.rend() && &*It != &MI; ++It)
    Live.stepBackward(*It);

  auto OverlapsSVA = [&](llvm::MCPhysReg R) {
    for (llvm::MCRegister SVAR : SVAReserved)
      if (TRI.regsOverlap(R, SVAR))
        return true;
    return false;
  };
  // A candidate we are allowed to park in the SVA and hand back: it must not
  // collide with the SVA storage itself, and must not be reserved for a
  // purpose instrumentation has to respect. Whether it is live is the
  // difference between the two tiers.
  auto IsSpillablePair = [&](llvm::MCPhysReg R) {
    return !OverlapsSVA(R) && !luthier::isReservedForApp(MF, R);
  };

  for (llvm::MCPhysReg Reg : llvm::AMDGPU::SGPR_64RegClass) {
    if (IsSpillablePair(Reg) && isDeadAndTakeableAt(MF, TRI, Live, Reg)) {
      Out.Pair = llvm::MCRegister(Reg);
      break;
    }
  }
  if (!Out.Pair) {
    // Tier 2: nothing is dead here. Borrow a live pair and save it in the
    // SVA around the injection. This needs a storage scheme to save into.
    if (!Out.SVS)
      return LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
          "TargetModulePatcherPass: could not scavenge SReg_64 for SI_CALL "
          "at PATCHPOINT in MF '{0}' MBB {1}: no pair is dead at the site, "
          "and SVStorageAndLoadLocations has no load plan recorded for this "
          "instrumentation point, so there is nowhere to spill one. Every "
          "MI in InjectedPayloadAndInstPoint should have one.",
          MF.getName(), MBB.getNumber()));
    for (llvm::MCPhysReg Reg : llvm::AMDGPU::SGPR_64RegClass) {
      if (IsSpillablePair(Reg)) {
        Out.Pair = llvm::MCRegister(Reg);
        Out.NeedsSVASpill = true;
        break;
      }
    }
  }
  if (!Out.Pair)
    return LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
        "TargetModulePatcherPass: could not scavenge SReg_64 for SI_CALL at "
        "PATCHPOINT in MF '{0}' MBB {1}: every pair either overlaps the "
        "SVA storage at the site or is reserved for the application.",
        MF.getName(), MBB.getNumber()));

  // If $scc is live across the patchpoint, the S_GETPC + S_ADD_U32 /
  // S_ADDC_U32 sequence (or the S_ADD_U64 on gfx12) will clobber it, so
  // we need a 32-bit SGPR to spill $scc into via S_CSELECT_B32 and
  // restore it via S_CMP_LG_U32. Same two tiers as the pair, except that
  // once the pair is being saved anyway a third saved SGPR is free.
  if (Live.contains(llvm::AMDGPU::SCC)) {
    auto IsSpillableSCCSave = [&](llvm::MCPhysReg R) {
      return IsSpillablePair(R) && !TRI.regsOverlap(R, Out.Pair);
    };
    for (llvm::MCPhysReg Reg : llvm::AMDGPU::SGPR_32RegClass) {
      if (IsSpillableSCCSave(Reg) && isDeadAndTakeableAt(MF, TRI, Live, Reg)) {
        Out.SCCSave = llvm::MCRegister(Reg);
        break;
      }
    }
    if (!Out.SCCSave && Out.SVS) {
      for (llvm::MCPhysReg Reg : llvm::AMDGPU::SGPR_32RegClass) {
        if (IsSpillableSCCSave(Reg)) {
          Out.SCCSave = llvm::MCRegister(Reg);
          Out.NeedsSVASpill = true;
          break;
        }
      }
    }
    if (!Out.SCCSave)
      return LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
          "TargetModulePatcherPass: $scc is live at the PATCHPOINT in MF "
          "'{0}' MBB {1} but no SGPR_32 could be scavenged for the "
          "SCC save slot (disjoint from the SReg_64 pair {2} and any "
          "SVA-storage regs at the site), and none could be spilled to the "
          "state value array either.",
          MF.getName(), MBB.getNumber(),
          llvm::printReg(Out.Pair, &TRI)));
  }
  LLVM_DEBUG(luthier::dbgs()
             << "[TargetModulePatcherPass]   scavenged "
             << llvm::printReg(Out.Pair, &TRI) << " SCCSave="
             << (Out.SCCSave ? llvm::printReg(Out.SCCSave, &TRI)
                             : llvm::printReg(llvm::MCRegister(), &TRI))
             << " needsSVASpill=" << Out.NeedsSVASpill << " in MF '"
             << MF.getName() << "' MBB " << MBB.getNumber() << "\n");
  return Out;
}

/// Replace \p PatchpointMI with an outlined-payload call sequence:
///   S_GETPC_B64 $pair
///   S_ADD_U32  $pair.sub0, $pair.sub0, @callee@rel32@lo
///   S_ADDC_U32 $pair.sub1, $pair.sub1, @callee@rel32@hi
///   SI_CALL    $pair, $pair, @callee
/// This mirrors the direct-call sequence stock \c SITargetLowering emits.
///
/// The pair MUST be non-overlapping with any SVA-storage reg at the site
/// (see \c scavengeSGPRsAtSite). It is normally also dead there; when it is
/// not, \c ScavengedPatchpointRegs::NeedsSVASpill is set and this function
/// brackets the sequence with the site SVS's long-jump save, so the pair is
/// free between the save and the matching reload after the \c SI_CALL.
///
/// A per-call-site continuation \c MCSymbol is attached as the post-instr
/// symbol of the emitted \c SI_CALL and returned to the caller —
/// \c rewritePayloadReturn uses it to materialize the return address
/// via \c S_GETPC when the payload clobbers the scavenged pair.
///
/// Both the \c PATCHPOINT MI and \p ExternHandle (the target-
/// module extern declaration the marker references) are erased here as
/// a pair.
static llvm::MCSymbol *
emitSICallAtPatchpoint(llvm::MachineInstr &PatchpointMI,
                       llvm::Function &PayloadFn, llvm::Function &ExternHandle,
                       const ScavengedPatchpointRegs &Regs,
                       const StateValueArraySpecs &Specs) {
  assert(PatchpointMI.getOpcode() == llvm::TargetOpcode::PATCHPOINT &&
         "emitSICallAtPatchpoint expects a PATCHPOINT MI");
  auto &MF = *PatchpointMI.getMF();
  const auto &ST = MF.getSubtarget<llvm::GCNSubtarget>();
  const auto *TII = ST.getInstrInfo();
  const auto *TRI = ST.getRegisterInfo();
  const llvm::DebugLoc DL;
  const llvm::MCRegister ScavengedPair = Regs.Pair;
  const llvm::MCRegister SCCSaveSGPR = Regs.SCCSave;

  // Wait on SMEM loads before writing into any SGPRs.
  // FIXME: Add logic to only emit this when necessary
  const llvm::AMDGPU::IsaVersion IV = llvm::AMDGPU::getIsaVersion(ST.getCPU());
  (void)llvm::BuildMI(*PatchpointMI.getParent(), PatchpointMI, DL,
                      TII->get(llvm::AMDGPU::S_WAITCNT))
      .addImm(llvm::AMDGPU::encodeWaitcnt(IV, llvm::AMDGPU::getVmcntBitMask(IV),
                                          llvm::AMDGPU::getExpcntBitMask(IV),
                                          /*Lgkmcnt=*/0));

  // Nothing was dead at this site, so the registers we are about to build the
  // call out of still hold application values. Park them in the SVA first;
  // the matching reload goes in right after the SI_CALL, at the address the
  // payload returns to. On every storage scheme but the plain-VGPR one this
  // splits the block, so the PATCHPOINT's parent is re-read below rather than
  // cached across the call.
  if (Regs.NeedsSVASpill)
    Regs.SVS->emitLongJumpSGPRSpill(*PatchpointMI.getParent(),
                                    PatchpointMI.getIterator(),
                                    longJumpSpillList(Regs, *TRI), Specs);
  auto &MBB = *PatchpointMI.getParent();

  // If $scc is live across the patchpoint, snapshot it into SCCSaveSGPR
  // before the S_ADD(C) sequence clobbers it. S_CSELECT_B32 reads $scc
  // but does not modify it, so this is a pure spill:
  //   SCCSaveSGPR = ($scc ? 1 : 0)
  if (SCCSaveSGPR) {
    (void)llvm::BuildMI(MBB, PatchpointMI, DL,
                        TII->get(llvm::AMDGPU::S_CSELECT_B32), SCCSaveSGPR)
        .addImm(1)
        .addImm(0);
  }

  // Materialize the callee address into ScavengedPair. Emitted as
  // top-level MIs (not a bundle) so any post-instr symbols added later
  // are visible to AsmPrinter's per-instruction emission loop, and to
  // match the canonical unbundled pattern used by upstream
  // SIInstrInfo::insertIndirectBranch.
  llvm::BuildMI(MBB, PatchpointMI, DL, TII->get(llvm::AMDGPU::S_GETPC_B64),
                ScavengedPair);
  if (ST.has64BitLiterals()) {
    // +4 compensates for S_GETPC_B64 returning PC-of-next-instr
    (void)llvm::BuildMI(MBB, PatchpointMI, DL,
                        TII->get(llvm::AMDGPU::S_ADD_U64), ScavengedPair)
        .addReg(ScavengedPair)
        .addGlobalAddress(&PayloadFn, /*Offset=*/4,
                          llvm::SIInstrInfo::MO_REL32);
  } else {
    llvm::MCRegister Sub0 = TRI->getSubReg(ScavengedPair, llvm::AMDGPU::sub0);
    llvm::MCRegister Sub1 = TRI->getSubReg(ScavengedPair, llvm::AMDGPU::sub1);
    // On hardware where S_GETPC_B64 zero-extends the 48-bit PC instead of
    // sign-extending it, the high half comes back with bits [63:48] cleared.
    // S_SEXT_I32_I16 re-derives them from bit 47 (i.e. bit 15 of the high
    // word). It is a plain SOP1 that does not touch $scc, so it is safe
    // inside the SCCSaveSGPR-protected region. Adding it also pushes the
    // S_ADD_U32 4 bytes further from the S_GETPC, which both REL32 addends
    // below have to absorb.
    int64_t Adjust = 0;
    if (ST.hasGetPCZeroExtension()) {
      (void)llvm::BuildMI(MBB, PatchpointMI, DL,
                          TII->get(llvm::AMDGPU::S_SEXT_I32_I16), Sub1)
          .addReg(Sub1);
      Adjust = 4;
    }
    // S_GETPC_B64 returns the address of the instruction after it, but each
    // REL32 relocation is resolved against the address of its own literal
    // operand: 4 bytes into the S_ADD_U32, and 12 bytes into the S_ADD_U32
    // for the S_ADDC_U32's literal. Both halves must encode the *same*
    // 64-bit delta, so the lo/hi addends differ. These are the same
    // constants upstream SIInstrInfo::expandPostRAPseudo applies when it
    // lowers SI_PC_ADD_REL_OFFSET.
    (void)llvm::BuildMI(MBB, PatchpointMI, DL,
                        TII->get(llvm::AMDGPU::S_ADD_U32), Sub0)
        .addReg(Sub0)
        .addGlobalAddress(&PayloadFn, /*Offset=*/Adjust + 4,
                          llvm::SIInstrInfo::MO_REL32);
    (void)llvm::BuildMI(MBB, PatchpointMI, DL,
                        TII->get(llvm::AMDGPU::S_ADDC_U32), Sub1)
        .addReg(Sub1)
        .addGlobalAddress(&PayloadFn, /*Offset=*/Adjust + 12,
                          llvm::SIInstrInfo::MO_REL32 + 1);
  }

  // Restore $scc from SCCSaveSGPR before the SI_CALL.
  if (SCCSaveSGPR) {
    (void)llvm::BuildMI(MBB, PatchpointMI, DL,
                        TII->get(llvm::AMDGPU::S_CMP_LG_U32))
        .addReg(SCCSaveSGPR)
        .addImm(0);
  }

  // SI_CALL — same pair as dst and src, so post-swap the pair holds
  // the return address for the payload's S_SETPC_B64_return.
  auto CallMI = llvm::BuildMI(MBB, PatchpointMI, DL,
                              TII->get(llvm::AMDGPU::SI_CALL), ScavengedPair)
                    .addReg(ScavengedPair)
                    .addGlobalAddress(&PayloadFn);

  // Mark the caller's frame as containing calls now that we've inserted a
  // SI_CALL. Without this, AMDGPUResourceUsageAnalysis takes its no-calls
  // early-return path
  MF.getFrameInfo().setHasCalls(true);

  // Continuation symbol pinned at the point control returns to. Used by
  // rewritePayloadReturn's Case-B trampoline when the payload has
  // clobbered ScavengedPair before its return terminator.  Must be a
  // *named* temp symbol: the Case-B trampoline references it via
  // \c ContSym@rel32@lo / \c ContSym@rel32@hi (see \c rewritePayloadReturn)
  // and MC only emits an R_AMDGPU_REL32_LO/HI relocation when the target
  // symbol has an ELF entry — anonymous temp symbols
  // (\c createTempSymbol under \c UseNamesOnTempLabels=false) get folded
  // away with no name, so the reloc points at \c "" and the linker
  // rejects the object.
  llvm::MCSymbol *ContSym = MF.getContext().createNamedTempSymbol(
      "luthier_call_ret");
  CallMI->setPostInstrSymbol(MF, ContSym);

  // Hand the application's values back at the point control returns to.
  // \p ContSym is a *post-instr* symbol on the SI_CALL, so it resolves to the
  // first byte after it — which is exactly where this reload starts. The
  // insertion point is the PATCHPOINT MI (everything above was built ahead of
  // it), so the reload lands between the call and the marker we are about to
  // erase.
  if (Regs.NeedsSVASpill)
    Regs.SVS->emitLongJumpSGPRRestore(*CallMI->getParent(),
                                      std::next(CallMI->getIterator()),
                                      longJumpSpillList(Regs, *TRI), Specs);

  // Drop the MI-level use first, then rewire the surviving IR-level
  // ones. Erasing the PATCHPOINT MI accounts for the MachineOperand
  // reference; the extern handle can still show up as an IR use because
  // TraceFunctionTranslator (\c TraceFunctionTranslator.cpp:2165 —
  // PATCHPOINT case) lifted every marker into a
  // \c call @luthier.patchpoint.N(ptr @ExternHandle, ...) inside the
  // target-module Function's trace IR body, and those trace calls are
  // real \c llvm::Use s that outlive the PATCHPOINT MI. RAUW them to
  // \p PayloadFn: types match (both the extern and the definition are
  // \c void()) and \c movePayloadMFIntoTarget is about to install
  // \p PayloadFn in the target module under this same name, so the
  // trace IR ends up pointing at the payload's real definition. That
  // also matters for the move itself — leaving the extern in place
  // would collide with \p PayloadFn 's name on the module and LLVM
  // would auto-rename it, silently breaking the
  // \c getGlobalAddress(&PayloadFn) references we just baked into the
  // \c SI_CALL sequence above.
  PatchpointMI.eraseFromParent();
  if (!ExternHandle.use_empty())
    ExternHandle.replaceAllUsesWith(&PayloadFn);
  ExternHandle.eraseFromParent();
  return ContSym;
}

/// Move the payload's IR \c Function from \p IModule into \p TargetModule
/// and steal its cached \c MachineFunctionAnalysis::Result from \p IFAM
/// into \p TargetFAM without deep-cloning the underlying
/// \c MachineFunction.
///
/// The steal is done via the \c FAMResults / \c FAMResultLists ADL tags
/// declared above. The \c unique_ptr owning the result is moved between the
/// two FAMs' storage, so the \c MachineFunction itself never moves.
///
/// Fails if \p IFAM has no cached \c MachineFunctionAnalysis result for
/// \p PayloadFn.
llvm::Error movePayloadMFIntoTarget(llvm::Function &PayloadFn,
                                    llvm::Module &TargetModule,
                                    llvm::FunctionAnalysisManager &IFAM,
                                    llvm::FunctionAnalysisManager &TargetFAM,
                                    const llvm::ValueToValueMapTy &VMap) {
  llvm::Module &IModule = *PayloadFn.getParent();
  LLVM_DEBUG(luthier::dbgs()
             << "[TargetModulePatcherPass]   movePayloadMFIntoTarget '"
             << PayloadFn.getName() << "'\n");

  // 1. Detach the IR Function from IModule and attach to TargetModule.
  // Identity is preserved — existing references remain valid.
  IModule.getFunctionList().remove(PayloadFn.getIterator());
  TargetModule.getFunctionList().push_back(&PayloadFn);

  // Remap any \c MO_GlobalAddress operand in the payload's MIR that still
  // names an IModule-side stand-in. \c moveIModuleIntoTarget's Pass 1 did
  // an IR-level \c replaceAllUsesWith when it merged the placeholder
  // declaration with the target-module definition and populated \p VMap
  // with the survivor, but that only fixes IR \c Use edges — MI operands
  // reference their \c GlobalValue directly and are invisible to IR RAUW.
  // Left un-remapped they turn into dangling pointers the moment Pass 1
  // erases the placeholder in \c DeclsToErase, and the assembly printer
  // crashes in \c Mangler::getNameWithPrefix on the freed GV.
  if (auto *MFRes =
          IFAM.getCachedResult<llvm::MachineFunctionAnalysis>(PayloadFn)) {
    for (llvm::MachineBasicBlock &MBB : MFRes->getMF()) {
      for (llvm::MachineInstr &MI : MBB.instrs()) {
        for (llvm::MachineOperand &MO : MI.operands()) {
          if (!MO.isGlobal())
            continue;
          auto It = VMap.find(MO.getGlobal());
          if (It == VMap.end())
            continue;
          auto *NewGV = llvm::cast<llvm::GlobalValue>(It->second);
          if (NewGV == MO.getGlobal())
            continue;
          MO.ChangeToGA(NewGV, MO.getOffset(), MO.getTargetFlags());
        }
      }
    }
  }

  // 2. Splice the MFAnalysis result entry between the two FAMs.
  llvm::AnalysisKey *const ID = llvm::MachineFunctionAnalysis::ID();
  auto &IResults = IFAM.*get(FAMResultsTag{});
  auto &ILists = IFAM.*get(FAMResultListsTag{});
  auto &TResults = TargetFAM.*get(FAMResultsTag{});
  auto &TLists = TargetFAM.*get(FAMResultListsTag{});

  auto ResIt = IResults.find({ID, &PayloadFn});
  if (ResIt == IResults.end())
    return LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
        "TargetModulePatcherPass: payload function '{0}' has no cached "
        "MachineFunctionAnalysis result in the IModule's FAM — the "
        "ISel/machine-passes stage must have failed to lower it.",
        PayloadFn.getName()));

  FAMResultConceptT *Result = ResIt->second;
  FAMResultListT &ISlot = ILists[&PayloadFn];
  FAMResultListT &TSlot = TLists[&PayloadFn];

  // Results are heap allocated behind the list's unique_ptrs, so moving
  // the owning entry between the two lists leaves \c Result (and the
  // \c MachineFunction it owns) at the same address.
  auto ListIt = llvm::find_if(
      ISlot, [ID](const auto &Entry) { return Entry.first == ID; });
  if (ListIt == ISlot.end())
    return LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
        "TargetModulePatcherPass: IModule's FAM indexes a "
        "MachineFunctionAnalysis result for '{0}' that is missing from its "
        "per-function result list.",
        PayloadFn.getName()));
  TSlot.emplace_back(ID, std::move(ListIt->second));
  ISlot.erase(ListIt);

  // 3. Update the index maps. Erase from IFAM, insert into TargetFAM
  // with the same result pointer.
  IResults.erase(ResIt);
  TResults[{ID, &PayloadFn}] = Result;

  // 4. Clean up the IModule's per-function list slot if it became empty
  // (mirrors AnalysisManager::clear behavior).
  if (ISlot.empty())
    ILists.erase(&PayloadFn);

  return llvm::Error::success();
}

/// Hand the application's SGPR values back to the payload, at the very top
/// of its entry block.
///
/// This has to precede \c InjectedPayloadPEIPass 's prologue, which writes
/// the app's SP / FP / \c EXEC into exactly the lanes the long-jump save
/// borrowed (\c InjectedPayloadPEIPass.cpp emits those at
/// \c SkipPHIsAndLabels(begin()) ) — reloading first is what frees the lanes
/// for it. It also overwrites the return address \c SI_CALL left in the
/// pair, which is why \c rewritePayloadReturn is forced onto the \c ContSym
/// trampoline whenever the save is in play.
///
/// \c createSCCSafeSequenceOfMIs splits *below* its split point, so the entry
/// block stays the entry block and the address the \c SI_CALL targets does
/// not move.
///
/// This composes with \c InjectedPayloadPreserveLiveRegsPass either way the
/// payload treats the borrowed registers. That pass emits its save copies at
/// the entry block's first terminator and its restore copies just ahead of
/// the return terminator, so this reload lands before the saves and the
/// re-spill in \c rewritePayloadReturn lands after the restores. A payload
/// that leaves the pair alone therefore round-trips the application's value
/// untouched; a payload that deliberately writes it (in which case
/// \c InjectedPayloadPreserveLiveRegsPass excludes it from its preserve set,
/// since the write is the instrumentation's intent) has that write carried
/// back out to the application through the same lanes.
static void emitPayloadEntrySGPRRestore(llvm::MachineFunction &PayloadMF,
                                        const ScavengedPatchpointRegs &Regs,
                                        const StateValueArraySpecs &Specs) {
  assert(Regs.NeedsSVASpill && Regs.SVS &&
         "emitPayloadEntrySGPRRestore called without a pending SVA save");
  const auto &TRI =
      *PayloadMF.getSubtarget<llvm::GCNSubtarget>().getRegisterInfo();
  llvm::MachineBasicBlock &EntryMBB = PayloadMF.front();
  LLVM_DEBUG(luthier::dbgs()
             << "[TargetModulePatcherPass]   emitPayloadEntrySGPRRestore '"
             << PayloadMF.getName() << "' pair="
             << llvm::printReg(Regs.Pair, &TRI) << "\n");
  Regs.SVS->emitLongJumpSGPRRestore(EntryMBB, EntryMBB.begin(),
                                    longJumpSpillList(Regs, TRI), Specs);
}

/// Pick the 32-bit SGPR that holds \c $scc across a payload's Case-B return
/// trampoline.
///
/// \c InjectedPayloadPreserveLiveRegsPass has already emitted a
/// <tt>$scc = COPY vregN</tt> just ahead of \p RetMI to hand the caller's
/// \c $scc back, and the trampoline's \c S_ADD_U32 / \c S_ADDC_U32 clobber
/// it, so it has to be parked somewhere for the length of those two
/// instructions.
///
/// Two tiers, mirroring the call site:
///   1. An SGPR that is dead at \p RetMI. Liveness is seeded with
///      \c addLiveOutsNoPristines plus \c addAppOwnedRegisters against the
///      *target* function, not this one. \c addLiveOuts would pull in
///      \c addPristines , which on a payload — it goes through real
///      prolog/epilog insertion, so its callee-saved info is valid — marks
///      every callee-saved SGPR the payload never touched as live out. That
///      is nearly the whole file, and it is the wrong question anyway:
///      "callee-saved and unmodified here" says nothing about whether the
///      application has a value in the register. What does answer that is
///      the application's launch budget, and that lives on the target
///      function (\p Regs.TargetMF) — a payload carries neither
///      \c luthier-app-num-sgpr nor \c amdgpu-num-sgpr, so asking it yields
///      the subtarget maximum and calls every register owned.
///   2. Failing that — and on a kernel whose wave was launched with most of
///      the SGPR file, nothing is dead here — borrow one anyway and set
///      \p ParkInSVA so the caller brackets it with the same SVA save the
///      pair uses.
///
/// Either way the result is disjoint from \p ScavengedPair and from the SVA
/// storage. When the pair is itself being parked, its \c $scc slot has
/// already been freed alongside it and is simply reused.
static llvm::Expected<llvm::MCRegister>
selectSCCTrampolineSlot(const llvm::MachineFunction &PayloadMF,
                        const ScavengedPatchpointRegs &Regs,
                        llvm::MCRegister ScavengedPair,
                        const llvm::MachineInstr &RetMI, bool &ParkInSVA) {
  ParkInSVA = false;
  // The site's $scc slot was parked in the SVA along with the pair, so it is
  // already free here and already known disjoint from both the pair and the
  // SVA storage.
  if (Regs.NeedsSVASpill)
    return Regs.SCCSave;

  const auto &ST = PayloadMF.getSubtarget<llvm::GCNSubtarget>();
  const auto *TRI = ST.getRegisterInfo();
  const llvm::MachineBasicBlock &MBB = *RetMI.getParent();

  llvm::LivePhysRegs Live(*TRI);
  Live.addLiveOutsNoPristines(MBB);
  if (Regs.TargetMF)
    luthier::addAppOwnedRegisters(*Regs.TargetMF, Live);
  // Step backward THROUGH RetMI so \c Live picks up the terminator's
  // implicit uses: InjectedPayloadPreserveLiveRegsPass attaches an
  // implicit-use of every payload-preserved physreg to the return
  // terminator so RA sees them as live-out, and missing those would let us
  // clobber a caller-visible value.
  for (auto It = MBB.rbegin(); It != MBB.rend(); ++It) {
    Live.stepBackward(*It);
    if (&*It == &RetMI)
      break;
  }

  // The SVA storage regs are off-limits here just as they are at the call
  // site: the absolute-flat-scratch schemes hold their flat-scratch shadow and
  // their scratch SGPR there, and the payload's own prologue/epilogue reads
  // them.
  llvm::SmallVector<llvm::MCRegister, 4> SVAReserved;
  if (Regs.SVS)
    Regs.SVS->getAllStorageRegisters(SVAReserved);
  // Asking \c MRI.isReserved would reject every SGPR above the payload's own
  // allocation cap, which is precisely the pool this may draw from: the
  // instrumented kernel is granted max(kernel, payload) SGPRs, so going over
  // the payload's original budget is fine.
  auto Usable = [&](llvm::MCPhysReg Reg) {
    if (TRI->regsOverlap(Reg, ScavengedPair))
      return false;
    if (llvm::any_of(SVAReserved, [&](llvm::MCRegister SVAR) {
          return TRI->regsOverlap(Reg, SVAR);
        }))
      return false;
    return !luthier::isReservedForApp(PayloadMF, Reg);
  };

  for (llvm::MCPhysReg Reg : llvm::reverse(llvm::AMDGPU::SGPR_32RegClass))
    if (Usable(Reg) && isDeadAndTakeableAt(PayloadMF, *TRI, Live, Reg))
      return llvm::MCRegister(Reg);

  // Tier 2: borrow a live one and park it in the SVA around the trampoline.
  if (!Regs.SVS)
    return LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
        "TargetModulePatcherPass: no SGPR_32 is dead in payload '{0}' MBB "
        "{1} to preserve $scc across the Case B return trampoline, and no "
        "state-value-array storage was resolved at the patch point to park "
        "one in.",
        PayloadMF.getName(), MBB.getNumber()));
  for (llvm::MCPhysReg Reg : llvm::reverse(llvm::AMDGPU::SGPR_32RegClass))
    if (Usable(Reg)) {
      ParkInSVA = true;
      return llvm::MCRegister(Reg);
    }
  return LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
      "TargetModulePatcherPass: every SGPR_32 in payload '{0}' MBB {1} "
      "either overlaps the return pair {2}, overlaps the state-value-array "
      "storage, or is reserved for the application; cannot preserve $scc "
      "across the Case B return trampoline.",
      PayloadMF.getName(), MBB.getNumber(),
      llvm::printReg(ScavengedPair, TRI)));
}

/// Rewrite every return terminator in \p PayloadMF so control lands back
/// at the caller's SI_CALL continuation \p ContSym via \p ScavengedPair.
///
/// Our SI_CALL emits into \p ScavengedPair via
/// \c S_SWAPPC_B64, so post-swap the pair holds the return address the
/// caller expects the payload to jump through. Two cases:
///
///   * **Case A** — no MI in the payload writes any sub-reg overlapping
///     \p ScavengedPair. The pair still holds the return address at every
///     return site, so we simply repoint each \c S_SETPC_B64_return's
///     operand to \p ScavengedPair.
///
///   * **Case B** — some MI clobbers \p ScavengedPair between entry and
///     the return. The pair's contents are stale, so we re-materialize
///     \p ContSym's address into it at every return site via the same
///     \c S_GETPC_B64 + \c S_ADD_U32 / \c S_ADDC_U32 pattern
///
/// When \c ScavengedPatchpointRegs::NeedsSVASpill is set, Case B is not a
/// choice: \c emitPayloadEntrySGPRRestore has already overwritten the pair
/// with the application's values on the way in, so the return address is
/// gone no matter what the payload body does. Each return site then parks
/// the app's values back in the SVA — freeing the pair again — before
/// building the trampoline.
llvm::Error rewritePayloadReturn(llvm::MachineFunction &PayloadMF,
                                 const ScavengedPatchpointRegs &Regs,
                                 const StateValueArraySpecs &Specs,
                                 llvm::MCSymbol *ContSym,
                                 bool PreserveSCCInCaseB) {
  const auto &ST = PayloadMF.getSubtarget<llvm::GCNSubtarget>();
  const auto *TII = ST.getInstrInfo();
  const auto *TRI = ST.getRegisterInfo();
  auto &MCCtx = PayloadMF.getContext();
  const llvm::MCRegister ScavengedPair = Regs.Pair;
  const llvm::MCRegister Sub0 =
      TRI->getSubReg(ScavengedPair, llvm::AMDGPU::sub0);
  const llvm::MCRegister Sub1 =
      TRI->getSubReg(ScavengedPair, llvm::AMDGPU::sub1);

  // Detect whether ANY MI in the payload defines any sub-reg overlapping
  // ScavengedPair. Return terminators themselves are uses; their operand
  // is not a def, so scanning all_defs is safe against false positives.
  // With the SVA save in play the answer is a foregone conclusion — the
  // entry-block reload writes the pair — so skip the scan.
  bool ScavClobbered = Regs.NeedsSVASpill;
  for (const llvm::MachineBasicBlock &MBB : PayloadMF) {
    if (ScavClobbered)
      break;
    for (const llvm::MachineInstr &MI : MBB) {
      for (const llvm::MachineOperand &MO : MI.all_defs()) {
        if (!MO.isReg())
          continue;
        llvm::Register R = MO.getReg();
        if (!R.isPhysical())
          continue;
        if (TRI->regsOverlap(R, ScavengedPair)) {
          ScavClobbered = true;
          break;
        }
      }
      if (ScavClobbered)
        break;
    }
  }
  LLVM_DEBUG(luthier::dbgs()
             << "[TargetModulePatcherPass]   rewritePayloadReturn '"
             << PayloadMF.getName()
             << "' ScavengedPair=" << llvm::printReg(ScavengedPair, TRI)
             << " clobbered=" << ScavClobbered << "\n");

  // Collect return terminators. Snapshot before mutating so we don't
  // invalidate the MBB iterator while inserting into the same MBB.
  llvm::SmallVector<llvm::MachineInstr *, 4> Returns;
  for (llvm::MachineBasicBlock &MBB : PayloadMF)
    for (llvm::MachineInstr &MI : MBB)
      if (MI.isReturn())
        Returns.push_back(&MI);

  for (llvm::MachineInstr *RetMI : Returns) {
    if (RetMI->getOpcode() != llvm::AMDGPU::S_SETPC_B64_return)
      return LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
          "TargetModulePatcherPass: unexpected return opcode {0} in "
          "payload '{1}' — expected S_SETPC_B64_return post-PEI.",
          RetMI->getOpcode(), PayloadMF.getName()));

    // Pick the $scc trampoline slot first, while the block is still intact:
    // the SVA parks below split it on every scheme but the plain-VGPR one,
    // and the liveness walk wants the original instruction sequence.
    llvm::MCRegister SCCTrampSave;
    bool ParkSCCTrampSave = false;
    if (ScavClobbered && PreserveSCCInCaseB) {
      auto SlotOrErr = selectSCCTrampolineSlot(PayloadMF, Regs, ScavengedPair,
                                               *RetMI, ParkSCCTrampSave);
      if (!SlotOrErr)
        return SlotOrErr.takeError();
      SCCTrampSave = *SlotOrErr;
    }

    // Park the application's values back in the SVA so the registers the
    // trampoline needs are free. This lands after InjectedPayloadPEIPass's
    // epilogue, which has already read the app's SP / FP / EXEC back out of
    // the very lanes we are about to reuse. On every storage scheme but the
    // plain-VGPR one it splits the block, so the parent is read afterwards.
    //
    // When the pair is being parked its $scc slot rides along in the same
    // call (longJumpSpillList already includes it); otherwise the $scc slot
    // is parked on its own and handed back before the return, since the
    // caller is not expecting it to have moved.
    llvm::SmallVector<llvm::MCRegister, 3> ToPark;
    if (Regs.NeedsSVASpill)
      ToPark = longJumpSpillList(Regs, *TRI);
    else if (ParkSCCTrampSave)
      ToPark.push_back(SCCTrampSave);
    if (!ToPark.empty())
      Regs.SVS->emitLongJumpSGPRSpill(*RetMI->getParent(),
                                      RetMI->getIterator(), ToPark, Specs);
    auto &MBB = *RetMI->getParent();
    const llvm::DebugLoc DL;

    if (!ScavClobbered) {
      // Case A: repoint the setpc's use to ScavengedPair.
      llvm::MachineOperand &RAOp = RetMI->getOperand(0);
      RAOp.setReg(ScavengedPair);
      RAOp.setIsUndef(false);
      continue;
    }

    // Case B: rematerialize ContSym's address into ScavengedPair.
    // S_GETPC + S_ADD(C) are emitted as top-level MIs, not bundled: the
    // post-instr symbol on the S_GETPC has to be a definition AsmPrinter
    // actually emits, and MachineInstrBundleIterator hides bundle-interior
    // MIs from the emitFunctionBody loop (AsmPrinter.cpp), so a label on a
    // bundled MI is silently dropped and the (ContSym - PostGetPCLabel)
    // fixup fails MC's relocatable-expression check. Upstream
    // SIInstrInfo::insertIndirectBranch emits this same triple unbundled.
    const bool Has64BitLiterals =
        PayloadMF.getSubtarget<llvm::GCNSubtarget>().has64BitLiterals();

    if (SCCTrampSave) {
      // Spill $scc into SCCTrampSave: SCCTrampSave = ($scc ? 1 : 0).
      // S_CSELECT_B32 reads $scc without modifying it. Emitted after the SVA
      // save above, which leaves $scc alone (V_WRITELANE_B32 does not touch
      // it, and the spilled/AGPR schemes wrap their sequence in
      // createSCCSafeSequenceOfMIs).
      (void)llvm::BuildMI(MBB, RetMI, DL,
                          TII->get(llvm::AMDGPU::S_CSELECT_B32), SCCTrampSave)
          .addImm(1)
          .addImm(0);
    }

    // Emit the same PC-relative sequence \c SI_PC_ADD_REL_OFFSET would
    // expand into for a direct branch to \p ContSym. Handing the offset
    // to MC as a symbol-difference wrapped in AND/ASHR (the previous
    // shape) fails \c MCExpr::evaluateAsRelocatable — the AMDGPU reloc
    // set has no "low/high 32 bits of a symbol difference" primitive,
    // and MC never gets to the point of folding the inner
    // \c (ContSym - PostGetPCLabel) to a constant. Using
    // \c ContSym@rel32@lo / \c ContSym@rel32@hi with the same +4/+12
    // addends the call-site half of this pass uses (see
    // \c emitSICallAtPatchpoint above) lowers to plain
    // \c R_AMDGPU_REL32_LO / \c R_AMDGPU_REL32_HI relocations MC knows
    // how to encode, and the linker resolves them against \p ContSym 's
    // in-section address for free.
    (void)llvm::BuildMI(MBB, RetMI, DL, TII->get(llvm::AMDGPU::S_GETPC_B64),
                        ScavengedPair);
    int64_t Adjust = 0;
    if (ST.hasGetPCZeroExtension()) {
      // Sign-extend the high half — same rationale as in the call-site
      // sequence: hardware whose \c S_GETPC_B64 zero-extends the 48-bit
      // PC needs the high word re-derived from bit 47 before the
      // \c REL32_HI add.  Pushes the \c S_ADD_U32 4 bytes further from
      // the \c S_GETPC, which both REL32 addends below absorb.
      (void)llvm::BuildMI(MBB, RetMI, DL,
                          TII->get(llvm::AMDGPU::S_SEXT_I32_I16), Sub1)
          .addReg(Sub1);
      Adjust = 4;
    }
    // Wrapping \p ContSym in an \c MCSymbolRefExpr with the
    // \c AMDGPUMCExpr::S_REL32_LO / \c S_REL32_HI specifier reaches
    // \c AMDGPUELFObjectWriter as \c R_AMDGPU_REL32_LO / \c R_AMDGPU_REL32_HI
    // (see \c AMDGPUELFObjectWriter.cpp:57-60); the +4/+12 addend is the
    // standard offset-from-S_GETPC-return-address to each add's literal
    // operand, matching \c SIInstrInfo::expandPostRAPseudo 's
    // \c SI_PC_ADD_REL_OFFSET expansion.
    auto EquateOffset = [&](llvm::StringRef Prefix,
                            llvm::AMDGPUMCExpr::Specifier Spec,
                            int64_t Addend) {
      llvm::MCSymbol *Sym = MCCtx.createTempSymbol(Prefix,
                                                   /*AlwaysAddSuffix=*/true);
      Sym->setVariableValue(llvm::MCBinaryExpr::createAdd(
          llvm::MCSymbolRefExpr::create(ContSym, Spec, MCCtx),
          llvm::MCConstantExpr::create(Addend, MCCtx), MCCtx));
      return Sym;
    };
    llvm::MCSymbol *OffsetLo = EquateOffset(
        "luthier_payload_ret_lo", llvm::AMDGPUMCExpr::S_REL32_LO, Adjust + 4);
    llvm::MCSymbol *OffsetHi = EquateOffset(
        "luthier_payload_ret_hi", llvm::AMDGPUMCExpr::S_REL32_HI, Adjust + 12);
    (void)llvm::BuildMI(MBB, RetMI, DL, TII->get(llvm::AMDGPU::S_ADD_U32))
        .addReg(Sub0, llvm::RegState::Define)
        .addReg(Sub0)
        .addSym(OffsetLo, llvm::SIInstrInfo::MO_FAR_BRANCH_OFFSET);
    (void)llvm::BuildMI(MBB, RetMI, DL, TII->get(llvm::AMDGPU::S_ADDC_U32))
        .addReg(Sub1, llvm::RegState::Define)
        .addReg(Sub1)
        .addSym(OffsetHi, llvm::SIInstrInfo::MO_FAR_BRANCH_OFFSET);
    (void)Has64BitLiterals;

    // Restore $scc right before the return terminator, after the
    // trampoline's S_ADD(C) has finished clobbering it. S_CMP_LG_U32
    // sets $scc = (SCCTrampSave != 0), the exact round-trip of the
    // S_CSELECT_B32 save above. S_SETPC_B64_return does not read $scc,
    // so this becomes the live value the caller sees at ContSym.
    if (SCCTrampSave) {
      (void)llvm::BuildMI(MBB, RetMI, DL,
                          TII->get(llvm::AMDGPU::S_CMP_LG_U32))
          .addReg(SCCTrampSave)
          .addImm(0);
    }

    // Hand the borrowed $scc slot back. Only when it was parked on its own:
    // if the pair was parked too then this register went into the SVA
    // alongside it and the *caller* reloads the whole set at ContSym.
    //
    // Emitted after the S_CMP_LG_U32 above so the reload cannot disturb the
    // just-restored $scc — V_READLANE_B32 does not touch it, and the
    // spilled/AGPR schemes wrap their sequence in createSCCSafeSequenceOfMIs.
    // It cannot disturb the return address either: it writes only this
    // register, the courier VGPR, and the SVA storage regs, all of which are
    // disjoint from the pair.
    if (ParkSCCTrampSave)
      Regs.SVS->emitLongJumpSGPRRestore(*RetMI->getParent(),
                                        RetMI->getIterator(), {SCCTrampSave},
                                        Specs);

    llvm::MachineOperand &RAOp = RetMI->getOperand(0);
    RAOp.setReg(ScavengedPair);
    RAOp.setIsUndef(false);
  }
  return llvm::Error::success();
}

/// Map a \c ScalarValueArgument to the AMDGPU \c PreloadedValue that supplies
/// its bits as a hardware preload. Returns \c std::nullopt for SVA entries
/// whose value the initial-entry kernel prologue computes out of the extended
/// kernarg buffer instead:
///  * \c IMPLICIT_ARG_BUFFER is the extended kernarg pointer offset to the
///    instrumentation implicit args;
///  * \c DISPATCH_PTR is the *original* dispatch packet the launcher passes in
///    the extended kernarg buffer, not the hardware-preloaded one (which
///    points at the instrumented dispatch packet).
static std::optional<llvm::AMDGPUFunctionArgInfo::PreloadedValue>
preloadedValueForSVA(ScalarValueArgument SA) {
  switch (SA) {
  case IMPLICIT_ARG_BUFFER:
  case DISPATCH_PTR:
    return std::nullopt;
  case DISPATCH_ID:
    return ScalarValueArgumentInfo<DISPATCH_ID>::PreloadEnumVal;
  case QUEUE_PTR:
    return ScalarValueArgumentInfo<QUEUE_PTR>::PreloadEnumVal;
  case WORKGROUP_ID_X:
    return ScalarValueArgumentInfo<WORKGROUP_ID_X>::PreloadEnumVal;
  case WORKGROUP_ID_Y:
    return ScalarValueArgumentInfo<WORKGROUP_ID_Y>::PreloadEnumVal;
  case WORKGROUP_ID_Z:
    return ScalarValueArgumentInfo<WORKGROUP_ID_Z>::PreloadEnumVal;
  }
  static_assert(SCALAR_VALUE_ARGUMENT_LAST == WORKGROUP_ID_Z,
                "add case to preloadedValueForSVA");
  return std::nullopt;
}

/// Per-target-kernel preamble info computed from IPIP and the payloads'
/// side-effects: the union of \c ScalarValueArgument s the attached payloads
/// request, and the hidden (implicit) kernel arguments they consume.
struct SVAKernelSetupInfo {
  llvm::SmallDenseSet<ScalarValueArgument, 8> RequestedKernelArguments{};
  llvm::SmallDenseSet<amdgpu::hsamd::ValueKind, 32>
      ImplicitArgsExplicitlyRequested{};
};

/// Fold every injected-payload function targeting \p KernelMF into a
/// single \c SVAKernelSetupInfo describing the union of
/// \c ScalarValueArgument sources and hidden kernel arguments the payloads
/// request. Payloads targeting a different MF are skipped.
///
/// The target module only ever carries one initial-entry-point kernel
/// (attributed with \c InitialEntryPointAttr by \c CodeDiscoveryPass),
/// and prologue emission is only meaningful there — device-function
/// target MFs never get a kernel prologue. Callers pass that single
/// kernel MF in and receive the prologue spec for it.
SVAKernelSetupInfo
computeInitialEntryKernelSVAInfo(const llvm::MachineFunction &KernelMF,
                                 llvm::Module &IModule,
                                 llvm::FunctionAnalysisManager &IFAM,
                                 const InjectedPayloadAndInstPoint &IPIP,
                                 const IPPredicatedLiveness &IPLiveness) {
  SVAKernelSetupInfo Info;

  // Partial-callgraph fallback. When the prototype callgraph isn't
  // fully recovered, some payloads/trace functions may be reached via
  // unresolved edges and their side-effects aren't visible in the
  // per-payload scan below. Conservatively request every SVA and mark every
  // impl-arg opt-out attr for clearing on the instrumented kernel, so the
  // AMDGPUAttributor can't drop any of them.
  if (!IPLiveness.isFullyDiscovered()) {
    LLVM_DEBUG(luthier::dbgs()
               << "[TargetModulePatcherPass]     "
                  "IPLiveness not fully discovered; forcing all "
                  "implicit args on for kernel '"
               << KernelMF.getName() << "'\n");
    for (std::underlying_type_t<ScalarValueArgument> I =
             SCALAR_VALUE_ARGUMENT_FIRST;
         I <= SCALAR_VALUE_ARGUMENT_LAST; ++I)
      Info.RequestedKernelArguments.insert(
          static_cast<ScalarValueArgument>(I));
    for (auto Attr : {amdgpu::hsamd::ValueKind::HiddenHostcallBuffer,
                      amdgpu::hsamd::ValueKind::HiddenHeapV1,
                      amdgpu::hsamd::ValueKind::HiddenMultiGridSyncArg,
                      amdgpu::hsamd::ValueKind::HiddenDefaultQueue,
                      amdgpu::hsamd::ValueKind::HiddenCompletionAction,
                      amdgpu::hsamd::ValueKind::HiddenQueuePtr,
                      amdgpu::hsamd::ValueKind::HiddenPrintfBuffer})
      Info.ImplicitArgsExplicitlyRequested.insert(Attr);
  }

  for (llvm::Function &PayloadFn : IModule) {
    if (!PayloadFn.hasFnAttribute(InjectedPayloadAttribute))
      continue;
    if (!IPIP.contains(PayloadFn))
      continue;
    const llvm::MachineInstr *AppMI = IPIP.at(PayloadFn);
    if (AppMI->getMF() != &KernelMF)
      continue;

    // Union the payload's requested SVA scalar-value arguments and
    // its transitively-used implicit args into the kernel's entry
    // set.
    const InjectedPayloadSideEffects &SE =
        IFAM.getResult<InjectedPayloadSideEffectsAnalysis>(PayloadFn);
    for (ScalarValueArgument SA : SE.svas())
      Info.RequestedKernelArguments.insert(SA);
    for (amdgpu::hsamd::ValueKind Attr : SE.implicit_args())
      Info.ImplicitArgsExplicitlyRequested.insert(Attr);
  }
  return Info;
}

/// Rewrite the initial-entry kernel's IR signature and attributes so that
/// \c AMDGPUAsmPrinter emits the kernel descriptor and metadata of the
/// extended kernel argument ABI (see \c ExtendedKernargABI ):
///  * arg 0 becomes a \c byref([36 x i8]) \c align(8) record, i.e. the
///    explicit prefix of the extended kernarg buffer, which puts the hidden
///    arguments at \c alignTo(36, 8) == 40;
///  * every \c amdgpu-no-<hidden arg> attr the payloads need is cleared, and
///    the hidden-argument block is always emitted.
llvm::Error
applyExtendedKernargABIToKernelSignature(llvm::Function &KernelF,
                                         const SVAKernelSetupInfo &Info) {
  if (KernelF.arg_size() < 1)
    return LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
        "TargetModulePatcherPass: kernel '{0}' has no kernarg buffer "
        "parameter; CodeDiscoveryPass must always synthesize one",
        KernelF.getName()));
  llvm::LLVMContext &Ctx = KernelF.getContext();
  llvm::Argument &Arg0 = *KernelF.arg_begin();
  Arg0.removeAttr(llvm::Attribute::ByRef);
  Arg0.removeAttr(llvm::Attribute::Alignment);
  llvm::AttrBuilder AB(Ctx);
  AB.addByRefAttr(llvm::ArrayType::get(llvm::Type::getInt8Ty(Ctx),
                                       ExtendedKernargABI::ExplicitPrefixSize));
  AB.addAlignmentAttr(llvm::Align(8));
  Arg0.addAttrs(AB);

  // The instrumentation implicit args are always present: the prologue reads
  // the dispatch's block counts and group sizes out of them.
  KernelF.removeFnAttr("amdgpu-no-implicitarg-ptr");
  KernelF.removeFnAttr("amdgpu-implicitarg-num-bytes");

  for (amdgpu::hsamd::ValueKind Attr : Info.ImplicitArgsExplicitlyRequested) {
    LLVM_DEBUG(luthier::dbgs()
               << "[TargetModulePatcherPass]       clearing fn-attr for "
                  "ValueKind="
               << static_cast<unsigned>(Attr) << " on kernel '"
               << KernelF.getName() << "'\n");
    switch (Attr) {
    case amdgpu::hsamd::ValueKind::HiddenHostcallBuffer:
      KernelF.removeFnAttr("amdgpu-no-hostcall-ptr");
      break;
    case amdgpu::hsamd::ValueKind::HiddenHeapV1:
      KernelF.removeFnAttr("amdgpu-no-heap-ptr");
      break;
    case amdgpu::hsamd::ValueKind::HiddenMultiGridSyncArg:
      KernelF.removeFnAttr("amdgpu-no-multigrid-sync-arg");
      break;
    case amdgpu::hsamd::ValueKind::HiddenDefaultQueue:
      KernelF.removeFnAttr("amdgpu-no-default-queue");
      break;
    case amdgpu::hsamd::ValueKind::HiddenCompletionAction:
      KernelF.removeFnAttr("amdgpu-no-completion-action");
      break;
    case amdgpu::hsamd::ValueKind::HiddenQueuePtr:
      // \c hidden_queue_ptr is a hidden kernarg the launcher writes
      // into the extended kernarg buffer — payloads consume it via
      // kernarg-load at its metadata-declared offset, not via a
      // preloaded SGPR. Force-enabling the QueuePtr HW preload here
      // would shift every subsequent user SGPR. Only the fn-attr clear is
      // needed so the streamer emits the metadata record.
      KernelF.removeFnAttr("amdgpu-no-queue-ptr");
      break;
    default:
      break;
    }
  }
  return llvm::Error::success();
}

/// The SGPRs the initial-entry kernel prologue computes in. See
/// \c pickPrologueTempSGPRs .
struct PrologueTempSGPRs {
  /// Instrumentation stack V# (queue's, then the wavefront's).
  llvm::MCRegister VSharp;
  /// Implicit-arg \c hidden_block_count_x / \c hidden_block_count_y .
  llvm::MCRegister BlockCount;
  /// Implicit-arg dwords holding \c hidden_group_size_{x|y<<16} and
  /// \c hidden_group_size_z .
  llvm::MCRegister GroupSize;
  /// Original application kernarg pointer.
  llvm::MCRegister AppKernarg;
  /// Original dispatch packet pointer.
  llvm::MCRegister OrigDispatchPtr;
  /// Per-wavefront instrumentation stack size.
  llvm::MCRegister PerWaveStackSize;
  /// Scalar scratch registers.
  std::array<llvm::MCRegister, 6> T;
};

/// Pick the SGPRs the initial-entry kernel prologue computes in. At kernel
/// entry every SGPR that is not a hardware preload holds an undefined value,
/// so any SGPR that is neither a post-aggregator preload position
/// ( \p NewPositions ), nor a position the application expects a preload in
/// ( \p Snapshot , written by the restore moves), nor inside the original
/// kernarg-preload destination range can be used without saving it. The
/// temps are laid out as one contiguous block placed above every one of
/// those registers, aligned to 4 so the V# lands in an \c SGPR_128 tuple.
llvm::Expected<PrologueTempSGPRs> pickPrologueTempSGPRs(
    const llvm::MachineFunction &MF,
    llvm::ArrayRef<std::pair<llvm::AMDGPUFunctionArgInfo::PreloadedValue,
                             llvm::MCRegister>>
        NewPositions,
    llvm::ArrayRef<std::pair<llvm::AMDGPUFunctionArgInfo::PreloadedValue,
                             llvm::MCRegister>>
        Snapshot,
    const ForceEnableResult &FR) {
  const auto &ST = MF.getSubtarget<llvm::GCNSubtarget>();
  const auto &TRI = *ST.getRegisterInfo();
  // One past the highest SGPR index that must not be touched.
  unsigned FirstFree = 0;
  const unsigned NumSGPRs = ST.getAddressableNumSGPRs();
  auto Exclude = [&](llvm::MCRegister R) {
    if (!R)
      return;
    for (unsigned I = 0; I < NumSGPRs; ++I)
      if (TRI.regsOverlap(llvm::MCRegister::from(llvm::AMDGPU::SGPR0 + I), R))
        FirstFree = std::max(FirstFree, I + 1);
  };
  for (const auto &[PV, R] : NewPositions)
    Exclude(R);
  for (const auto &[PV, R] : Snapshot)
    Exclude(R);
  Exclude(FR.OrigPreloadEndSGPR);

  constexpr unsigned NumTemps = 19;
  const unsigned Base = llvm::alignTo(FirstFree, 4);
  if (Base + NumTemps > NumSGPRs)
    return LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
        "TargetModulePatcherPass: kernel '{0}' has no room for the {1} "
        "prologue temporary SGPRs above s{2}",
        MF.getName(), NumTemps, Base));

  auto S = [&](unsigned I) {
    return llvm::MCRegister::from(llvm::AMDGPU::SGPR0 + Base + I);
  };
  auto Tuple = [&](unsigned I, const llvm::TargetRegisterClass &RC) {
    return TRI.getMatchingSuperReg(S(I), llvm::AMDGPU::sub0, &RC);
  };
  PrologueTempSGPRs Out;
  Out.VSharp = Tuple(0, llvm::AMDGPU::SGPR_128RegClass);
  Out.BlockCount = Tuple(4, llvm::AMDGPU::SGPR_64RegClass);
  Out.GroupSize = Tuple(6, llvm::AMDGPU::SGPR_64RegClass);
  Out.AppKernarg = Tuple(8, llvm::AMDGPU::SGPR_64RegClass);
  Out.OrigDispatchPtr = Tuple(10, llvm::AMDGPU::SGPR_64RegClass);
  Out.PerWaveStackSize = S(12);
  for (unsigned I = 0; I < Out.T.size(); ++I)
    Out.T[I] = S(13 + I);
  if (!Out.VSharp || !Out.BlockCount || !Out.GroupSize || !Out.AppKernarg ||
      !Out.OrigDispatchPtr)
    return LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
        "TargetModulePatcherPass: failed to form the prologue temporary SGPR "
        "tuples of kernel '{0}' at s{1}",
        MF.getName(), Base));
  return Out;
}

/// Emit the initial-entry kernel's prologue at its first instruction.
///
/// The kernel is launched with the extended kernel argument buffer described
/// by \c ExtendedKernargABI :
///   \verbatim
///   [0 , 8 ) original app kernarg ptr                    (u64)
///   [8 , 24) instrumentation stack V# of the queue       (4 x u32)
///   [24, 28) per-wavefront instrumentation stack size    (u32)
///   [28, 36) original dispatch packet ptr                (u64)
///   [40, ..) instrumentation implicit (hidden) arguments
///   \endverbatim
/// The prologue:
///  1. loads the queue's instrumentation stack V#, offsets its base by
///     <tt>(flatBlockID * wavesPerBlock + waveInBlock) * perWaveSize</tt>, and
///     stores the result (the current wavefront's instrumentation stack V#) in
///     the SVA's buffer resource store lanes;
///  2. on absolute flat scratch targets, computes the wave's flat scratch base
///     (\c FLAT_SCRATCH_INIT + \c PRIVATE_SEGMENT_WAVE_BYTE_OFFSET ) and
///     stores it in the SVA's flat scratch store lanes;
///  3. stores every requested \c ScalarValueArgument in its SVA lanes (the
///     original dispatch packet for \c DISPATCH_PTR, and the extended kernarg
///     pointer + 40 for \c IMPLICIT_ARG_BUFFER );
///  4. restores the application's preloaded SGPRs/VGPRs to the positions the
///     lifted kernel body reads them from, replacing the kernarg segment
///     pointer with the original app kernarg pointer and the dispatch pointer
///     with the original dispatch packet;
///  5. replaces the hardware kernarg preload (which would read the extended
///     buffer) with manual loads off the original app kernarg pointer.
///
/// Called once per pass — only the target module's initial-entry-point
/// kernel gets a prologue.
llvm::Error
emitInitialEntryKernelSetup(llvm::MachineFunction &KernelMF,
                            const SVAKernelSetupInfo &KernelInfo,
                            const SVStorageAndLoadLocations &SVLocations,
                            const StateValueArraySpecs &Specs) {
  LLVM_DEBUG(luthier::dbgs() << "[TargetModulePatcherPass] "
                                "emitInitialEntryKernelSetup for kernel '"
                             << KernelMF.getName() << "'\n");
  llvm::Function &KernelF = KernelMF.getFunction();

  // The kernel is always launched with the extended kernarg buffer, so its
  // descriptor and metadata must describe it regardless of whether any
  // instrumentation reaches it.
  LUTHIER_RETURN_ON_ERROR(
      applyExtendedKernargABIToKernelSignature(KernelF, KernelInfo));

  if (KernelMF.empty())
    return LUTHIER_MAKE_GENERIC_ERROR(
        llvm::formatv("TargetModulePatcherPass: kernel '{0}' has no MBBs; "
                      "cannot insert SVA setup",
                      KernelMF.getName()));
  llvm::MachineBasicBlock &EntryMBB = KernelMF.front();
  if (EntryMBB.empty())
    return LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
        "TargetModulePatcherPass: kernel '{0}' has an empty entry MBB; "
        "cannot insert SVA setup",
        KernelMF.getName()));
  llvm::MachineInstr &EntryInstr = EntryMBB.front();

  llvm::ArrayRef<StateValueStorageSegment> EntrySegments =
      SVLocations.getStorageIntervals(EntryMBB);
  if (EntrySegments.empty()) {
    if (!KernelInfo.RequestedKernelArguments.empty())
      return LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
          "TargetModulePatcherPass: kernel '{0}' has no SVA storage "
          "segment at entry; SV-load-locations analysis is inconsistent",
          KernelMF.getName()));
    LLVM_DEBUG(luthier::dbgs()
               << "[TargetModulePatcherPass]   kernel '" << KernelMF.getName()
               << "' has no SVA storage at entry, skipping prologue\n");
    return llvm::Error::success();
  }
  const StateValueArrayStorage &EntrySVS = EntrySegments.front().getSVS();
  llvm::MCRegister EntrySVSStorageReg = EntrySVS.getStateValueStorageReg();

  auto &ST = KernelMF.getSubtarget<llvm::GCNSubtarget>();
  const auto &TRI = *ST.getRegisterInfo();
  const auto &TII = *ST.getInstrInfo();
  const llvm::DebugLoc DL;
  LLVM_DEBUG(luthier::dbgs()
             << "[TargetModulePatcherPass]     entry SVS storage reg="
             << llvm::printReg(EntrySVSStorageReg, &TRI) << "\n");

  // Setup VGPR: SVA construction always happens in a VGPR (WRITELANE /
  // READLANE are how args flow in/out). Prefer the SVS analysis's
  // chosen storage when it's already a VGPR — the setup writes land
  // directly into the final storage and the final-move step below is
  // a no-op. If the analysis picked a spilled scheme (storage reg 0)
  // or an AGPR (non-\c VGPR_32RegClass reg), fall back to \c VGPR3
  // and, at the tail, emit a move into the permanent storage via
  // \c EntrySVS.emitCodeToStoreSVA. V3 is dead at kernel entry across
  // every supported target (the workitem IDs occupy at most V0-V2).
  llvm::MCRegister SVSStorageReg;
  bool SetupIsFinalStorage;
  if (EntrySVSStorageReg &&
      llvm::AMDGPU::VGPR_32RegClass.contains(EntrySVSStorageReg)) {
    SVSStorageReg = EntrySVSStorageReg;
    SetupIsFinalStorage = true;
  } else {
    SVSStorageReg = llvm::AMDGPU::VGPR3;
    SetupIsFinalStorage = false;
  }
  LLVM_DEBUG(luthier::dbgs()
             << "[TargetModulePatcherPass]     setup SVA VGPR="
             << llvm::printReg(SVSStorageReg, &TRI)
             << (SetupIsFinalStorage ? " (== final storage)"
                                     : " (V3; moved to final at tail)")
             << "\n");

  auto WriteLane = [&](llvm::MCRegister Src, unsigned Lane) {
    (void)llvm::BuildMI(EntryMBB, EntryInstr, DL,
                        TII.get(llvm::AMDGPU::V_WRITELANE_B32), SVSStorageReg)
        .addReg(Src)
        .addImm(Lane)
        .addReg(SVSStorageReg);
  };
  auto SOP2 = [&](unsigned Opc, llvm::MCRegister Dst, llvm::MCRegister Src0,
                  auto Src1) {
    auto MIB = llvm::BuildMI(EntryMBB, EntryInstr, DL, TII.get(Opc), Dst)
                   .addReg(Src0);
    if constexpr (std::is_same_v<decltype(Src1), llvm::MCRegister>)
      MIB.addReg(Src1);
    else
      MIB.addImm(Src1);
  };
  auto SLoad = [&](unsigned Opc, llvm::MCRegister Dst, llvm::MCRegister Base,
                   unsigned ByteOffset) {
    (void)llvm::BuildMI(EntryMBB, EntryInstr, DL, TII.get(Opc), Dst)
        .addReg(Base)
        .addImm(llvm::AMDGPU::convertSMRDOffsetUnits(ST, ByteOffset))
        .addImm(/*cpol=*/0);
  };
  auto SMov = [&](llvm::MCRegister Dst, llvm::MCRegister Src) {
    (void)llvm::BuildMI(EntryMBB, EntryInstr, DL,
                        TII.get(llvm::AMDGPU::S_MOV_B32), Dst)
        .addReg(Src);
  };
  auto Sub = [&](llvm::MCRegister R, unsigned Channel) {
    return TRI.getSubReg(R, llvm::SIRegisterInfo::getSubRegFromChannel(Channel));
  };

  // Snapshot every preloaded arg's physical position BEFORE the
  // aggregator below tears the ArgInfo down and re-materializes at
  // canonical positions. The restore-move loop later uses this to
  // shuffle preloaded args back to the OldReg positions the app
  // kernel's already-codegened MIR reads.
  auto &SIMFI = *KernelMF.getInfo<llvm::SIMachineFunctionInfo>();
  llvm::SmallVector<
      std::pair<llvm::AMDGPUFunctionArgInfo::PreloadedValue, llvm::MCRegister>,
      16>
      PreloadedArgSnapshot;
  for (auto PV : AllPreloadedValues) {
    if (llvm::MCRegister R = SIMFI.getPreloadedReg(PV))
      PreloadedArgSnapshot.push_back({PV, R});
  }

  const unsigned OrigPreloadLength =
      SIMFI.getUserSGPRInfo().getNumKernargPreloadSGPRs();

  // Flat scratch is absolute (i.e. not architected but still used) on this
  // target; the SVA reserves flat scratch store lanes exactly in this case.
  const bool HasAbsoluteFlatScratch =
      ST.hasFlatScratchEnabled() && !ST.hasArchitectedFlatScratch();

  // Build the union of preloads the prologue needs.
  //   * KERNARG_SEGMENT_PTR: base of the extended kernarg buffer.
  //   * WORKGROUP_ID_* and WORKITEM_ID_*: the wavefront's flattened index,
  //     used to locate its instrumentation stack.
  //   * FLAT_SCRATCH_INIT + PSWO on absolute flat scratch targets: the
  //     wave's flat scratch base the payloads install into FLAT_SCR.
  //   * Every requested SVA that maps to a hardware preload.
  using AMDPV = llvm::AMDGPUFunctionArgInfo;
  llvm::SmallSet<AMDPV::PreloadedValue, 16> RequiredPreloads;
  for (AMDPV::PreloadedValue PV :
       {AMDPV::KERNARG_SEGMENT_PTR, AMDPV::WORKGROUP_ID_X,
        AMDPV::WORKGROUP_ID_Y, AMDPV::WORKGROUP_ID_Z, AMDPV::WORKITEM_ID_X,
        AMDPV::WORKITEM_ID_Y, AMDPV::WORKITEM_ID_Z})
    RequiredPreloads.insert(PV);
  if (HasAbsoluteFlatScratch) {
    RequiredPreloads.insert(AMDPV::FLAT_SCRATCH_INIT);
    RequiredPreloads.insert(AMDPV::PRIVATE_SEGMENT_WAVE_BYTE_OFFSET);
  }
  for (ScalarValueArgument SA : KernelInfo.RequestedKernelArguments) {
    if (auto PV = preloadedValueForSVA(SA))
      RequiredPreloads.insert(*PV);
  }

  // Single aggregated force-enable: clears the ArgInfo + counters and
  // re-materializes (RequiredPreloads ∪ PreloadedArgSnapshot) at
  // canonical physreg positions in \c AllPreloadedValues order. The
  // hardware kernarg preload is always disabled: it would preload the first
  // dwords of the extended kernarg buffer rather than the app's arguments.
  ForceEnableResult FR = forceEnableRequestedUserSGPRPreloads(
      SIMFI, ST, TRI, KernelF, RequiredPreloads, PreloadedArgSnapshot,
      OrigPreloadLength, /*AlwaysDisableKernargPreload=*/true);
  llvm::DenseMap<AMDPV::PreloadedValue, llvm::MCRegister> NewPosMap(
      FR.NewPositions.begin(), FR.NewPositions.end());
  auto NewReg = [&](AMDPV::PreloadedValue PV) -> llvm::Expected<llvm::MCRegister> {
    auto It = NewPosMap.find(PV);
    if (It == NewPosMap.end() || !It->second)
      return LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
          "TargetModulePatcherPass: kernel '{0}' requires preloaded value "
          "{1} but the preload aggregator did not install it",
          KernelMF.getName(), static_cast<unsigned>(PV)));
    return It->second;
  };

  llvm::Expected<PrologueTempSGPRs> TempsOrErr = pickPrologueTempSGPRs(
      KernelMF, FR.NewPositions, PreloadedArgSnapshot, FR);
  LUTHIER_RETURN_ON_ERROR(TempsOrErr.takeError());
  const PrologueTempSGPRs &Tmp = *TempsOrErr;
  const auto &T = Tmp.T;

  llvm::Expected<llvm::MCRegister> ExtKernargOrErr =
      NewReg(AMDPV::KERNARG_SEGMENT_PTR);
  LUTHIER_RETURN_ON_ERROR(ExtKernargOrErr.takeError());
  const llvm::MCRegister ExtKernarg = *ExtKernargOrErr;
  LLVM_DEBUG(luthier::dbgs()
             << "[TargetModulePatcherPass]     extended kernarg ptr="
             << llvm::printReg(ExtKernarg, &TRI)
             << " V# temp=" << llvm::printReg(Tmp.VSharp, &TRI) << "\n");

  // 1. Load everything the prologue needs out of the extended kernarg
  //    buffer, then wait on all of it at once.
  SLoad(llvm::AMDGPU::S_LOAD_DWORDX2_IMM, Tmp.AppKernarg, ExtKernarg,
        ExtendedKernargABI::AppKernargPtrOffset);
  SLoad(llvm::AMDGPU::S_LOAD_DWORDX4_IMM, Tmp.VSharp, ExtKernarg,
        ExtendedKernargABI::InstrStackVSharpOffset);
  SLoad(llvm::AMDGPU::S_LOAD_DWORD_IMM, Tmp.PerWaveStackSize, ExtKernarg,
        ExtendedKernargABI::PerWaveInstrStackSizeOffset);
  SLoad(llvm::AMDGPU::S_LOAD_DWORDX2_IMM, Tmp.OrigDispatchPtr, ExtKernarg,
        ExtendedKernargABI::OrigDispatchPtrOffset);
  SLoad(llvm::AMDGPU::S_LOAD_DWORDX2_IMM, Tmp.BlockCount, ExtKernarg,
        ExtendedKernargABI::ImplicitArgsOffset +
            ExtendedKernargABI::HiddenBlockCountXOffset);
  SLoad(llvm::AMDGPU::S_LOAD_DWORDX2_IMM, Tmp.GroupSize, ExtKernarg,
        ExtendedKernargABI::ImplicitArgsOffset +
            ExtendedKernargABI::HiddenGroupSizeXOffset);
  (void)llvm::BuildMI(EntryMBB, EntryInstr, DL,
                      TII.get(llvm::AMDGPU::S_WAITCNT))
      .addImm(0);

  // 2. The wavefront's instrumentation stack V#.
  {
    // Lane 0 of a wavefront is always active at kernel entry and holds the
    // wave's first work-item, so its flattened work-item ID divided by the
    // wavefront size is the wave's index within its work-group.
    auto ReadTid = [&](AMDPV::PreloadedValue PV,
                       llvm::MCRegister Dst) -> llvm::Error {
      llvm::Expected<llvm::MCRegister> Src = NewReg(PV);
      LUTHIER_RETURN_ON_ERROR(Src.takeError());
      const auto *ArgDesc = std::get<0>(SIMFI.getPreloadedValue(PV));
      if (!ArgDesc || !ArgDesc->isRegister())
        return LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
            "TargetModulePatcherPass: kernel '{0}' work-item ID {1} is not "
            "preloaded in a register",
            KernelMF.getName(), static_cast<unsigned>(PV)));
      (void)llvm::BuildMI(EntryMBB, EntryInstr, DL,
                          TII.get(llvm::AMDGPU::V_READFIRSTLANE_B32), Dst)
          .addReg(*Src);
      // On packed-TID targets the ID occupies a 10-bit sub-range of V0;
      // S_BFE_U32's immediate is (Width << 16) | Offset.
      if (unsigned Mask = ArgDesc->getMask(); Mask != ~0u)
        SOP2(llvm::AMDGPU::S_BFE_U32, Dst, Dst,
             (llvm::popcount(Mask) << 16) | llvm::countr_zero(Mask));
      return llvm::Error::success();
    };
    const llvm::MCRegister GSXY = Sub(Tmp.GroupSize, 0);
    const llvm::MCRegister GSZ = Sub(Tmp.GroupSize, 1);
    const llvm::MCRegister BCX = Sub(Tmp.BlockCount, 0);
    const llvm::MCRegister BCY = Sub(Tmp.BlockCount, 1);
    const unsigned WaveSizeLog2 = ST.getWavefrontSizeLog2();

    // T0 = blockDim.x, T1 = blockDim.y, GSZ = blockDim.z
    SOP2(llvm::AMDGPU::S_AND_B32, T[0], GSXY, 0xffff);
    SOP2(llvm::AMDGPU::S_LSHR_B32, T[1], GSXY, 16);
    SOP2(llvm::AMDGPU::S_AND_B32, GSZ, GSZ, 0xffff);
    // T3, T4, T5 = lane 0's work-item ID x, y, z
    LUTHIER_RETURN_ON_ERROR(ReadTid(AMDPV::WORKITEM_ID_X, T[3]));
    LUTHIER_RETURN_ON_ERROR(ReadTid(AMDPV::WORKITEM_ID_Y, T[4]));
    LUTHIER_RETURN_ON_ERROR(ReadTid(AMDPV::WORKITEM_ID_Z, T[5]));
    // T3 = waveInBlock = (x + y * dimX + z * dimX * dimY) >> log2(waveSize)
    SOP2(llvm::AMDGPU::S_MUL_I32, T[4], T[4], T[0]);
    SOP2(llvm::AMDGPU::S_ADD_U32, T[3], T[3], T[4]);
    SOP2(llvm::AMDGPU::S_MUL_I32, T[2], T[0], T[1]);
    SOP2(llvm::AMDGPU::S_MUL_I32, T[5], T[5], T[2]);
    SOP2(llvm::AMDGPU::S_ADD_U32, T[3], T[3], T[5]);
    SOP2(llvm::AMDGPU::S_LSHR_B32, T[3], T[3], WaveSizeLog2);
    // T2 = wavesPerBlock = ceil(dimX * dimY * dimZ / waveSize)
    SOP2(llvm::AMDGPU::S_MUL_I32, T[2], T[2], GSZ);
    SOP2(llvm::AMDGPU::S_ADD_U32, T[2], T[2],
         (1u << WaveSizeLog2) - 1);
    SOP2(llvm::AMDGPU::S_LSHR_B32, T[2], T[2], WaveSizeLog2);
    // T4 = flatBlockID = wg.x + wg.y * countX + wg.z * countX * countY
    llvm::Expected<llvm::MCRegister> WGX = NewReg(AMDPV::WORKGROUP_ID_X);
    LUTHIER_RETURN_ON_ERROR(WGX.takeError());
    llvm::Expected<llvm::MCRegister> WGY = NewReg(AMDPV::WORKGROUP_ID_Y);
    LUTHIER_RETURN_ON_ERROR(WGY.takeError());
    llvm::Expected<llvm::MCRegister> WGZ = NewReg(AMDPV::WORKGROUP_ID_Z);
    LUTHIER_RETURN_ON_ERROR(WGZ.takeError());
    SOP2(llvm::AMDGPU::S_MUL_I32, T[4], *WGY, BCX);
    SOP2(llvm::AMDGPU::S_ADD_U32, T[4], T[4], *WGX);
    SOP2(llvm::AMDGPU::S_MUL_I32, T[5], BCX, BCY);
    SOP2(llvm::AMDGPU::S_MUL_I32, T[5], T[5], *WGZ);
    SOP2(llvm::AMDGPU::S_ADD_U32, T[4], T[4], T[5]);
    // T4 = waveIndex = flatBlockID * wavesPerBlock + waveInBlock
    SOP2(llvm::AMDGPU::S_MUL_I32, T[4], T[4], T[2]);
    SOP2(llvm::AMDGPU::S_ADD_U32, T[4], T[4], T[3]);
    // T5:T4 = waveIndex * perWaveStackSize (64-bit)
    SOP2(llvm::AMDGPU::S_MUL_HI_U32, T[5], T[4], Tmp.PerWaveStackSize);
    SOP2(llvm::AMDGPU::S_MUL_I32, T[4], T[4], Tmp.PerWaveStackSize);
    // V#.base += offset. The base is 48 bits wide (dword 0 and the low 16
    // bits of dword 1); the launcher's buffer never crosses 2^48, so the
    // carry never reaches the stride field.
    SOP2(llvm::AMDGPU::S_ADD_U32, Sub(Tmp.VSharp, 0), Sub(Tmp.VSharp, 0),
         T[4]);
    SOP2(llvm::AMDGPU::S_ADDC_U32, Sub(Tmp.VSharp, 1), Sub(Tmp.VSharp, 1),
         T[5]);
    for (unsigned I = 0; I < 4; ++I)
      WriteLane(Sub(Tmp.VSharp, I),
                StateValueArraySpecs::getBufferRsrcStoreLane() + I);
  }

  // 3. The wavefront's flat scratch base on absolute flat scratch targets.
  if (HasAbsoluteFlatScratch) {
    std::optional<uint8_t> FSLane = Specs.getScratchStoreLane();
    if (!FSLane)
      return LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
          "TargetModulePatcherPass: kernel '{0}' targets absolute flat "
          "scratch but the SVA has no flat scratch store lanes",
          KernelMF.getName()));
    llvm::Expected<llvm::MCRegister> FSInit =
        NewReg(AMDPV::FLAT_SCRATCH_INIT);
    LUTHIER_RETURN_ON_ERROR(FSInit.takeError());
    llvm::Expected<llvm::MCRegister> PSWO =
        NewReg(AMDPV::PRIVATE_SEGMENT_WAVE_BYTE_OFFSET);
    LUTHIER_RETURN_ON_ERROR(PSWO.takeError());
    SOP2(llvm::AMDGPU::S_ADD_U32, T[0], Sub(*FSInit, 0), *PSWO);
    SOP2(llvm::AMDGPU::S_ADDC_U32, T[1], Sub(*FSInit, 1), 0);
    WriteLane(T[0], *FSLane);
    WriteLane(T[1], *FSLane + 1);
  }

  // 4. The requested scalar value arguments.
  LLVM_DEBUG(luthier::dbgs()
             << "[TargetModulePatcherPass]     "
                "RequestedKernelArguments count="
             << KernelInfo.RequestedKernelArguments.size() << "\n");
  for (ScalarValueArgument SA : KernelInfo.RequestedKernelArguments) {
    LLVM_DEBUG(luthier::dbgs() << "[TargetModulePatcherPass]       SVA arg="
                               << static_cast<unsigned>(SA) << "\n");
    auto LaneIt = Specs.findArgumentLane(SA);
    if (LaneIt == Specs.argument_lane_end())
      return LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
          "TargetModulePatcherPass: kernel '{0}' requests SVA arg {1} "
          "but the SVA specs do not assign it a lane",
          KernelMF.getName(), static_cast<unsigned>(SA)));
    const unsigned Lane = LaneIt->second;
    const int NumSlots =
        static_cast<int>(StateValueArraySpecs::getArgumentLaneSize(SA));

    llvm::MCRegister SrcReg;
    if (SA == DISPATCH_PTR) {
      SrcReg = Tmp.OrigDispatchPtr;
    } else if (SA == IMPLICIT_ARG_BUFFER) {
      SOP2(llvm::AMDGPU::S_ADD_U32, T[0], Sub(ExtKernarg, 0),
           ExtendedKernargABI::ImplicitArgsOffset);
      SOP2(llvm::AMDGPU::S_ADDC_U32, T[1], Sub(ExtKernarg, 1), 0);
      WriteLane(T[0], Lane);
      WriteLane(T[1], Lane + 1);
      continue;
    } else {
      std::optional<AMDPV::PreloadedValue> PV = preloadedValueForSVA(SA);
      assert(PV && "every other SVA is a hardware preload");
      llvm::Expected<llvm::MCRegister> R = NewReg(*PV);
      LUTHIER_RETURN_ON_ERROR(R.takeError());
      SrcReg = *R;
    }
    LUTHIER_RETURN_ON_ERROR(emitCodeToStoreSGPRKernelArg(
        EntryInstr, SrcReg, SVSStorageReg, /*SpillSlotStart=*/Lane, NumSlots,
        /*KillAfterUse=*/false));
  }

  // 5. Restore each shifted preloaded arg from its new (post-aggregator)
  // physical position back to the SGPR / VGPR the lifted kernel body
  // reads it from. The kernarg segment pointer and the dispatch pointer are
  // not restored from their preloads: the app gets the original kernarg
  // pointer and the original dispatch packet the launcher passed in the
  // extended kernarg buffer instead.
  for (const auto &[Class, OldReg] : PreloadedArgSnapshot) {
    llvm::MCRegister Src;
    if (Class == AMDPV::KERNARG_SEGMENT_PTR)
      Src = Tmp.AppKernarg;
    else if (Class == AMDPV::DISPATCH_PTR)
      Src = Tmp.OrigDispatchPtr;
    else if (auto NewIt = NewPosMap.find(Class); NewIt != NewPosMap.end())
      Src = NewIt->second;
    if (!Src || Src == OldReg)
      continue;
    const llvm::TargetRegisterClass *RC = TRI.getPhysRegBaseClass(OldReg);
    unsigned NumChannels = TRI.getRegSizeInBits(*RC) / 32;
    const bool IsVGPR = llvm::SIRegisterInfo::isVGPRClass(RC);
    const unsigned MoveOpc =
        IsVGPR ? llvm::AMDGPU::V_MOV_B32_e32 : llvm::AMDGPU::S_MOV_B32;
    LLVM_DEBUG(luthier::dbgs()
               << "[TargetModulePatcherPass]     restore preload class "
               << unsigned(Class) << ": " << llvm::printReg(Src, &TRI)
               << " -> " << llvm::printReg(OldReg, &TRI) << " (" << NumChannels
               << " x " << (IsVGPR ? "v32" : "s32") << ")\n");
    for (unsigned I = 0; I < NumChannels; ++I) {
      llvm::MCRegister OldSub = NumChannels == 1 ? OldReg : Sub(OldReg, I);
      llvm::MCRegister NewSub = NumChannels == 1 ? Src : Sub(Src, I);
      (void)llvm::BuildMI(EntryMBB, EntryInstr, DL, TII.get(MoveOpc), OldSub)
          .addReg(NewSub);
    }
  }

  // 6. Kernarg-preload replacement. The aggregator always disables the
  // hardware kernarg preload (it would read the first dwords of the extended
  // kernarg buffer), so load the original preload dwords off the original app
  // kernarg pointer into the range the lifted app kernel's MIR reads them
  // from. The temp holding the app kernarg pointer sits above that range (see
  // \c pickPrologueTempSGPRs ), so the loads can't clobber their own base.
  if (OrigPreloadLength > 0) {
    assert(FR.KernargPreloadDisabled &&
           "the aggregator must disable the HW kernarg preload");
    LLVM_DEBUG(luthier::dbgs()
               << "[TargetModulePatcherPass]     emitting manual S_LOAD_DWORD "
                  "for "
               << OrigPreloadLength << " preload dword(s)\n");
    // Read the original preload dword offset from the KD attr
    // (populated by CodeDiscoveryPass). A missing attr means the
    // original KD had offset 0.
    unsigned PreloadOffsetDwords = 0;
    if (KernelF.hasFnAttribute("amdgpu.kd.kernarg_preload_offset")) {
      KernelF.getFnAttribute("amdgpu.kd.kernarg_preload_offset")
          .getValueAsString()
          .getAsInteger(10, PreloadOffsetDwords);
    }
    for (unsigned I = 0; I < OrigPreloadLength; ++I) {
      llvm::MCRegister Dst =
          llvm::MCRegister::from(FR.OrigPreloadStartSGPR.id() + I);
      SLoad(llvm::AMDGPU::S_LOAD_DWORD_IMM, Dst, Tmp.AppKernarg,
            (PreloadOffsetDwords + I) * 4);
    }
    (void)llvm::BuildMI(EntryMBB, EntryInstr, DL,
                        TII.get(llvm::AMDGPU::S_WAITCNT))
        .addImm(0);
  }

  // 7. Move the SVA from the setup VGPR (V3 in the fallback path) into
  // the final storage picked by \c SVStorageAndLoadLocations. When
  // \c SetupIsFinalStorage is true, the setup writes already landed
  // in the picked VGPR — no move needed. Otherwise delegate to the
  // SVS's \c emitCodeToStoreSVA, which handles spilled / AGPR schemes
  // (scratch save-restore dance, AGPR write) uniformly.
  if (!SetupIsFinalStorage) {
    LLVM_DEBUG(luthier::dbgs() << "[TargetModulePatcherPass]     "
                                  "move SVA "
                               << llvm::printReg(SVSStorageReg, &TRI)
                               << " -> final SVS storage\n");
    EntrySVS.emitCodeToStoreSVA(EntryInstr, SVSStorageReg);
  }

  return llvm::Error::success();
}

/// Moves every non-payload global object -- globals, hooks, helper functions --
/// out of the IModule and into the target module, and re-homes each moved
/// definition's MIR into \p TargetFAM so the asm printer can find it. Injected
/// payloads are the only things left behind; Phase B.3 moves those into the
/// target module individually via \c movePayloadMFIntoTarget when it emits
/// each SI_CALL. \p VMap comes back populated so downstream operand-remap
/// consumers resolve correctly: a moved object maps to itself, and a
/// declaration that the target module already had maps to that one.
llvm::Error moveIModuleIntoTarget(llvm::Module &IModule,
                                  llvm::Module &TargetModule,
                                  llvm::FunctionAnalysisManager &IFAM,
                                  llvm::FunctionAnalysisManager &TargetFAM,
                                  llvm::ValueToValueMapTy &VMap) {
  LLVM_DEBUG(luthier::dbgs()
             << "[TargetModulePatcherPass] moveIModuleIntoTarget: "
             << "IModule has "
             << std::distance(IModule.global_begin(), IModule.global_end())
             << " global(s), " << IModule.size() << " function(s)\n");
  // Pass 0 — move, rather than copy, every tool global into the target module.
  // A moved GlobalVariable keeps its identity, so every reference to it — from
  // the IModule MIR that pass 2 clones and Phase B.3's moved payload MFs, and
  // from the target module afterwards — stays valid without remapping, and the
  // target
  // binary ends up with exactly one definition instead of a definition plus an
  // orphaned original. Copying instead left the definition behind in the
  // IModule and produced a second, separately-attributed GlobalVariable whose
  // initializer had to be re-derived.
  llvm::SmallVector<llvm::GlobalVariable *, 8> MovedGVs;
  for (auto &GV : IModule.globals()) {
    // The llvm.* metadata globals (llvm.used, llvm.compiler.used,
    // llvm.global.annotations, ...) list payloads and hooks, neither of which
    // is cloned into the target module. Moving them would drag those
    // references across, so they stay behind in the IModule.
    MovedGVs.push_back(&GV);
  }
  for (llvm::GlobalVariable *GV : MovedGVs) {
    LLVM_DEBUG(luthier::dbgs() << "[TargetModulePatcherPass]   move GV '"
                               << GV->getName() << "'\n");
    IModule.removeGlobalVariable(GV);
    TargetModule.insertGlobalVariable(GV);
    // cloneMFInto requires a VMap entry for every global operand it walks; a
    // moved global maps to itself.
    VMap[GV] = GV;
  }
  const unsigned MovedGVCount = MovedGVs.size();

  // Pass 1 — move every non-payload Function into the target module.
  //
  // Injected payloads stay behind: Phase B.3 inlines each of them at its
  // instrumentation point, so a copy here would be dead. Everything a payload
  // can reach — the hooks it calls, their helpers, and the declarations those
  // use — has to end up in the target module for the emitted object to be
  // self-contained.
  //
  // Moving rather than copying, exactly as for the globals above: the Function
  // keeps its identity, so every reference to it stays valid with no remapping,
  // and no second body-less definition is left behind. The previous copy left
  // the target module holding a fresh Function whose IR body was a lone
  // `unreachable`, with the real code only reachable through a cloned
  // MachineFunction.
  //
  // Declarations are the exception. The target module already declares the
  // AMDGPU intrinsics tool code calls, and moving a same-named Function in
  // would make LLVM rename it (`llvm.amdgcn.ballot.i32.1`) — invalid for an
  // intrinsic. Those are redirected to the target module's own declaration.
  unsigned SkippedPayloads = 0;
  unsigned RedirectedDecls = 0;
  llvm::SmallVector<llvm::Function *, 16> FuncsToMove;
  llvm::SmallVector<llvm::Function *, 8> DeclsToErase;
  for (llvm::Function &F : IModule.functions()) {
    if (F.hasFnAttribute(InjectedPayloadAttribute)) {
      ++SkippedPayloads;
      LLVM_DEBUG(luthier::dbgs() << "[TargetModulePatcherPass]   skip payload '"
                                 << F.getName() << "'\n");
      continue;
    }
    if (F.isDeclaration()) {
      if (llvm::Function *Existing = TargetModule.getFunction(F.getName());
          Existing && Existing->getFunctionType() == F.getFunctionType()) {
        // Merge the IModule declaration with the TargetModule definition.
        // Redirect the IR as well as the VMap. The functions moved below keep
        // their bodies, and a body still calling a Function the IModule owns
        // leaves a cross-module edge in the target module's call graph —
        // CallGraph::getOrInsertFunction asserts on exactly that ("Function not
        // in current module!") as soon as the asm printer's legacy pipeline
        // builds one. The VMap entry alone only fixes MIR global operands.
        //
        // \c PatchPCUsagesPass::emitEntryPointSeed plants an extern
        // declaration of every trace-relevant target-module Function in
        // IModule and threads it into the seed array's initializer, keeping
        // the initializer's Function references inside IModule so
        // \c LazyCallGraphAnalysis on IModule does not see a cross-module
        // Node (see \c CGSCCPassManager.cpp:683). Here is where those
        // placeholders finally rejoin the definitions they stood in for.
        F.replaceAllUsesWith(Existing);
        VMap[&F] = Existing;
        DeclsToErase.push_back(&F);
        ++RedirectedDecls;
        continue;
      }
    }
    FuncsToMove.push_back(&F);
  }
  for (llvm::Function *F : FuncsToMove) {
    LLVM_DEBUG(luthier::dbgs()
               << "[TargetModulePatcherPass]   move Fn '" << F->getName()
               << "' (decl=" << F->isDeclaration() << ")\n");
    IModule.getFunctionList().remove(F->getIterator());
    TargetModule.getFunctionList().push_back(F);
    // Moved, not cloned: it maps to itself.
    VMap[F] = F;
  }
  // Rewrite MI operands in payloads (still resident in IModule/IFAM at
  // this point — Phase B.3 is what moves them) whose \c MO_GlobalAddress
  // names one of the placeholder declarations we're about to drop. The
  // IR-level \c replaceAllUsesWith above only touched \c llvm::Use edges,
  // and \c MachineOperand::getGlobal() is not one of those. Once the
  // placeholder is freed by the erase loop below, \c ValueToValueMapTy's
  // \c CallbackVH removes the corresponding \c VMap entry automatically,
  // so any deferred remap (e.g. inside \c movePayloadMFIntoTarget) would
  // look up a stale pointer that no longer maps to anything. Fixing the
  // operands here — while both the source key and the survivor are
  // still live — is the only correct spot.
  for (llvm::Function &PayloadFn : IModule) {
    if (!PayloadFn.hasFnAttribute(InjectedPayloadAttribute))
      continue;
    auto *MFRes =
        IFAM.getCachedResult<llvm::MachineFunctionAnalysis>(PayloadFn);
    if (!MFRes)
      continue;
    for (llvm::MachineBasicBlock &MBB : MFRes->getMF()) {
      for (llvm::MachineInstr &MI : MBB.instrs()) {
        for (llvm::MachineOperand &MO : MI.operands()) {
          if (!MO.isGlobal())
            continue;
          auto It = VMap.find(MO.getGlobal());
          if (It == VMap.end())
            continue;
          auto *NewGV = llvm::cast<llvm::GlobalValue>(It->second);
          if (NewGV == MO.getGlobal())
            continue;
          MO.ChangeToGA(NewGV, MO.getOffset(), MO.getTargetFlags());
        }
      }
    }
  }
  // Drop the now-dead extern placeholders. RAUW above stripped their only
  // uses, so this cannot invalidate any operand of a still-live IR value —
  // and leaving them behind would ship an IModule holding declarations of
  // every target-module symbol that appeared in the seed.
  for (llvm::Function *F : DeclsToErase) {
    LLVM_DEBUG(luthier::dbgs()
               << "[TargetModulePatcherPass]   erase merged extern decl '"
               << F->getName() << "'\n");
    F->eraseFromParent();
  }

  // A moved global brings its initializer with it, and a moved function keeps
  // its body, so the only remapping left is for references that resolved to a
  // target-module declaration above. Redo the initializers through VMap; a
  // no-op for the common case of a tool counter initialized to zero.
  for (llvm::GlobalVariable *GV : MovedGVs) {
    if (!GV->hasInitializer())
      continue;
    GV->setInitializer(llvm::MapValue(GV->getInitializer(), VMap));
  }

  // Comdat re-homing.
  unsigned ReHomedComdats = 0;
  auto ReHomeComdat = [&](llvm::GlobalObject *GO) {
    const llvm::Comdat *SrcC = GO->getComdat();
    if (!SrcC)
      return;
    llvm::Comdat *DstC = TargetModule.getOrInsertComdat(SrcC->getName());
    DstC->setSelectionKind(SrcC->getSelectionKind());
    GO->setComdat(DstC);
    ++ReHomedComdats;
  };
  for (llvm::GlobalVariable *GV : MovedGVs)
    ReHomeComdat(GV);
  for (llvm::Function *F : FuncsToMove)
    ReHomeComdat(F);

  // Move global aliases.
  llvm::SmallVector<llvm::GlobalAlias *, 4> MovedAliases;
  for (llvm::GlobalAlias &GA : IModule.aliases())
    if (!GA.getName().starts_with("llvm."))
      MovedAliases.push_back(&GA);
  for (llvm::GlobalAlias *GA : MovedAliases) {
    LLVM_DEBUG(luthier::dbgs() << "[TargetModulePatcherPass]   move alias '"
                               << GA->getName() << "'\n");
    IModule.removeAlias(GA);
    TargetModule.insertAlias(GA);
    VMap[GA] = GA;
  }

  // Move global ifuncs.
  llvm::SmallVector<llvm::GlobalIFunc *, 4> MovedIFuncs;
  for (llvm::GlobalIFunc &GI : IModule.ifuncs())
    MovedIFuncs.push_back(&GI);
  for (llvm::GlobalIFunc *GI : MovedIFuncs) {
    LLVM_DEBUG(luthier::dbgs() << "[TargetModulePatcherPass]   move ifunc '"
                               << GI->getName() << "'\n");
    IModule.removeIFunc(GI);
    TargetModule.insertIFunc(GI);
    VMap[GI] = GI;
  }

  // Module-level inline asm.
  if (IModule.hasModuleInlineAsm()) {
    LLVM_DEBUG(luthier::dbgs()
               << "[TargetModulePatcherPass]   append module inline asm ("
               << IModule.getModuleInlineAsm().size() << " fragments)\n");
    for (llvm::Module::GlobalAsmFragment &Fragment :
         IModule.getModuleInlineAsm())
      TargetModule.appendModuleInlineAsm(std::move(Fragment));
    IModule.removeModuleInlineAsm();
  }

  // Pass 2 — re-home each moved definition's MIR.
  //
  // Moving the Function does not move its MachineFunction: that lives in the
  // instrumentation module's FunctionAnalysisManager, keyed by this Function,
  // while the asm printer looks the target module's MIR up in the target FAM.
  // Hand the MachineFunction over by moving the unique_ptr the analysis result
  // owns, rather than deep-copying the body into a freshly built MF.
  //
  // The MF has to arrive intact: its target-specific MachineFunctionInfo holds
  // post-LowerFormalArguments state — notably SIMachineFunctionInfo's user-SGPR
  // allocation counter — that a fresh MF built by MachineFunctionAnalysis::run
  // does not have and that nothing downstream recomputes. A copied-body MF
  // therefore emits a kernel descriptor advertising preloaded user SGPRs while
  // compute_pgm_rsrc2.USER_SGPR_COUNT reads 0; the hardware honours the count,
  // preloads nothing, and the kernel reads its kernarg segment through an
  // uninitialized SGPR pair.
  //
  // This has to run after the move loop so F->getParent() is the target module
  // when MachineFunctionAnalysis::run builds the (immediately replaced)
  // destination result. The MIR's global operands need no fixup: pass 0 moved
  // the globals themselves rather than copying them, so every GlobalValue the
  // moved MIR names keeps its identity across the module boundary.
  unsigned MovedMFs = 0;
  for (llvm::Function *F : FuncsToMove) {
    if (F->isDeclaration())
      continue;
    auto *SrcMFRes = IFAM.getCachedResult<llvm::MachineFunctionAnalysis>(*F);
    if (SrcMFRes == nullptr) {
      LLVM_DEBUG(luthier::dbgs() << "[TargetModulePatcherPass]   no MF for '"
                                 << F->getName() << "', skip MF re-home\n");
      continue; // Definition without lifted MIR — rare; nothing to re-home.
    }
    LLVM_DEBUG(luthier::dbgs()
               << "[TargetModulePatcherPass]   re-home MF '" << F->getName()
               << "' (" << SrcMFRes->getMF().size() << " MBB(s))\n");
    auto &DstMFRes = TargetFAM.getResult<llvm::MachineFunctionAnalysis>(*F);
    const auto MFMember = get(MFAnalysisResultMFTag());
    // Drops the freshly constructed destination MF and installs the source's in
    // its place. The source result is left holding nothing, so nothing may
    // query IFAM for this Function afterwards — it no longer lives in the
    // IModule either, so no later pass has cause to.
    DstMFRes.*MFMember = std::move(SrcMFRes->*MFMember);
    ++MovedMFs;
  }

  // Pass 3 — move named metadata (\c llvm.module.flags,
  // \c llvm.dbg.cu, \c llvm.ident, \c llvm.linker.options, and any
  // custom named MD the IModule carries) into the target module.
  unsigned MovedNamedMDs = 0;
  unsigned MergedNamedMDs = 0;
  llvm::SmallVector<llvm::NamedMDNode *, 8> NamedMDs;
  for (llvm::NamedMDNode &NMD : IModule.named_metadata())
    NamedMDs.push_back(&NMD);
  for (llvm::NamedMDNode *SrcNMD : NamedMDs) {
    if (llvm::NamedMDNode *ExistingDst =
            TargetModule.getNamedMetadata(SrcNMD->getName())) {
      LLVM_DEBUG(luthier::dbgs()
                 << "[TargetModulePatcherPass]   merge named MD '"
                 << SrcNMD->getName() << "' (" << SrcNMD->getNumOperands()
                 << " operand(s))\n");
      for (llvm::MDNode *Op : SrcNMD->operands())
        ExistingDst->addOperand(Op);
      ++MergedNamedMDs;
    } else {
      LLVM_DEBUG(luthier::dbgs()
                 << "[TargetModulePatcherPass]   move named MD '"
                 << SrcNMD->getName() << "' (" << SrcNMD->getNumOperands()
                 << " operand(s))\n");
      llvm::NamedMDNode *DstNMD =
          TargetModule.getOrInsertNamedMetadata(SrcNMD->getName());
      for (llvm::MDNode *Op : SrcNMD->operands())
        DstNMD->addOperand(Op);
      ++MovedNamedMDs;
    }
    IModule.eraseNamedMetadata(SrcNMD);
  }

  LLVM_DEBUG(luthier::dbgs()
             << "[TargetModulePatcherPass] moveIModuleIntoTarget "
                "done: "
             << MovedGVCount << " GV(s) moved, " << FuncsToMove.size()
             << " Fn(s) moved (" << SkippedPayloads << " payload(s) skipped, "
             << RedirectedDecls << " decl(s) redirected), " << MovedMFs
             << " MF(s) re-homed, " << ReHomedComdats << " comdat(s) re-homed, "
             << MovedAliases.size() << " alias(es) moved, "
             << MovedIFuncs.size() << " ifunc(s) moved, " << MovedNamedMDs
             << " named MD(s) moved, " << MergedNamedMDs
             << " named MD(s) merged\n");
  return llvm::Error::success();
}

/// Walk every non-indirect branch in \p MF, sum byte sizes via
/// \c TII.getInstSizeInBytes to estimate per-MBB layout offsets, and
/// report any branch whose target lies beyond \c s_branch's signed
/// 16-bit-word range (±131,068 bytes). When out-of-range branches are
/// found we currently emit a diagnostic and return their count — the
/// actual relax-to-\c s_setpc_b64 rewrite (with SGPR scavenging from
/// per-MBB live-ins and SVA-lane spill fallback per
/// \c StateValueArraySpecs::findLowestFreeLanes) is the next phase.
///
/// Why we need this even though stock LLVM \c BranchRelaxationPass
/// exists: \c CodeGenerator::printAssemblyFile invokes
/// \c TM.addAsmPrinter directly, skipping the standard post-RA
/// machine-pass chain. So no LLVM pass runs between TargetModulePatcher
/// and AsmPrinter; out-of-range branches would be silently emitted
/// with truncated displacements.
/// One entry per direct branch whose target lies beyond \c s_branch's
/// signed 16-bit-word range. Populated by \c detectOutOfRangeBranches
/// and consumed by the eventual \c s_setpc_b64 rewriter (task #26
/// rewrite phase, not yet implemented).
struct OutOfRangeBranchRecord {
  const llvm::MachineFunction *MF;
  const llvm::MachineInstr *Branch;
  const llvm::MachineBasicBlock *Target;
  int64_t BranchOffset;
  int64_t Delta;
};

unsigned
detectOutOfRangeBranches(const llvm::MachineFunction &MF,
                         llvm::SmallVectorImpl<OutOfRangeBranchRecord> &Out) {
  static constexpr int64_t kSBranchMaxBytes = (1LL << 18) - 4;
  const auto &TII = *MF.getSubtarget().getInstrInfo();
  llvm::DenseMap<const llvm::MachineBasicBlock *, int64_t> MBBOffset;
  int64_t Cursor = 0;
  for (const auto &MBB : MF) {
    MBBOffset[&MBB] = Cursor;
    for (const auto &MI : MBB)
      Cursor += TII.getInstSizeInBytes(MI);
  }
  LLVM_DEBUG(luthier::dbgs()
             << "[TargetModulePatcherPass]   detectOutOfRangeBranches MF='"
             << MF.getName() << "' totalSize=" << Cursor << " bytes\n");
  unsigned NumOutOfRange = 0;
  Cursor = 0;
  for (const auto &MBB : MF) {
    int64_t MIOffset = Cursor;
    for (const auto &MI : MBB) {
      if (MI.isBranch() && !MI.isIndirectBranch()) {
        if (auto *TargetMBB = TII.getBranchDestBlock(MI)) {
          int64_t TgtOff = MBBOffset[TargetMBB];
          int64_t Delta = TgtOff - (MIOffset + TII.getInstSizeInBytes(MI));
          if (Delta > kSBranchMaxBytes || Delta < -kSBranchMaxBytes) {
            ++NumOutOfRange;
            LLVM_DEBUG(luthier::dbgs()
                       << "[TargetModulePatcherPass]     out-of-range branch "
                          "at 0x"
                       << llvm::Twine::utohexstr(MIOffset) << " -> "
                       << llvm::printMBBReference(*TargetMBB)
                       << " delta=" << Delta << "B\n");
            Out.push_back({&MF, &MI, TargetMBB, MIOffset, Delta});
          }
        }
      }
      MIOffset += TII.getInstSizeInBytes(MI);
    }
    Cursor = MIOffset;
  }
  return NumOutOfRange;
}

} // namespace

llvm::PreservedAnalyses
TargetModulePatcherPass::run(Prototype &IP, PrototypeAnalysisManager &IPAM) {
  LLVM_DEBUG(luthier::dbgs() << "=== Luthier Target Module Patcher Pass ===\n");

  llvm::Module &IModule = IP.getInstrumentationModule();
  llvm::Module &TargetModule = IP.getTargetModule();
  LLVM_DEBUG(luthier::dbgs()
             << "[TargetModulePatcherPass] IModule='" << IModule.getName()
             << "' (" << IModule.size() << " function(s))\n");
  LLVM_DEBUG(luthier::dbgs() << "[TargetModulePatcherPass] TargetModule='"
                             << TargetModule.getName() << "' ("
                             << TargetModule.size() << " function(s))\n");

  llvm::LLVMContext &Ctx = IModule.getContext();

  // This pass reads both halves of the prototype, and each has its own
  // managers.
  llvm::FunctionAnalysisManager &TargetFAM =
      IPAM.getResult<TargetFunctionAnalysisManagerPrototypeProxy>(IP)
          .getManager();
  llvm::FunctionAnalysisManager &IFAM =
      IPAM.getResult<IModuleFunctionAnalysisManagerPrototypeProxy>(IP)
          .getManager();
  auto getTargetMF = [&](llvm::Function &F) -> llvm::MachineFunction & {
    return TargetFAM.getResult<llvm::MachineFunctionAnalysis>(F).getMF();
  };

  const SVStorageAndLoadLocations &SVLocations =
      IPAM.getResult<SVStorageAndLoadLocationsAnalysis>(IP);

  const StateValueArraySpecs &SVASpecs =
      IPAM.getResult<StateValueArraySpecsAnalysis>(IP);
  LLVM_DEBUG(luthier::dbgs()
             << "[TargetModulePatcherPass] SVASpecs resolved\n");

  const InjectedPayloadAndInstPoint &IPIP =
      IPAM.getResult<InjectedPayloadAndInstPointAnalysis>(IP);

  const IPPredicatedCFG &IPCFG =
      IPAM.getResult<IPPredCFGAnalysis>(IP).getVecCFG();
  const IPPredicatedLiveness &IPLiveness =
      IPAM.getResult<IPPredicatedLivenessAnalysis>(IP);

  /// Find the initial kernel function entry point
  llvm::MachineFunction *InitialEntryKernelMF = nullptr;
  for (llvm::Function &F : TargetModule) {
    if (!F.hasFnAttribute(InitialEntryPointAttr))
      continue;
    assert(!InitialEntryKernelMF &&
           "target module has multiple initial-entry-point functions");
    if (F.getCallingConv() == llvm::CallingConv::AMDGPU_KERNEL)
      InitialEntryKernelMF = &getTargetMF(F);
  }

  llvm::MachineFunctionAnalysisManager &TargetMFAM =
      IPAM.getResult<TargetMachineFunctionAnalysisManagerPrototypeProxy>(IP)
          .getManager();

  /// SVA Setup & Storage Code Emission
  /// For each target MF, walk SVStorageAndLoadLocations'
  /// StateValueStorageIntervals and emit the SVS switch code at each
  /// interval boundary.
  LLVM_DEBUG(luthier::dbgs() << "[TargetModulePatcherPass] === "
                                "Emit SVS Switches For MF ===\n");

  /// Resolve the partial-callgraph SVS handoff sites *before* any patching
  /// runs. \c SVLocations keys its storage intervals on the MBBs that
  /// existed when the analysis ran, and every emission step below splits
  /// MBBs, so the handoff sites have to be pinned to their MachineInstrs
  /// while those keys still resolve. See
  /// \c PartialCallgraphSVSHandoffPlan.
  llvm::DenseMap<const llvm::MachineFunction *, PartialCallgraphSVSHandoffPlan>
      HandoffPlans;
  for (llvm::Function &F : TargetModule) {
    if (F.isDeclaration())
      continue;
    llvm::MachineFunction &MF =
        TargetFAM.getResult<llvm::MachineFunctionAnalysis>(F).getMF();
    capturePartialCallgraphSVSHandoffPlan(MF, SVLocations,
                                          HandoffPlans[&MF]);
  }

  for (llvm::Function &F : TargetModule) {
    if (F.isDeclaration())
      continue;
    llvm::MachineFunction &MF =
        TargetFAM.getResult<llvm::MachineFunctionAnalysis>(F).getMF();
    emitSVSSwitchesForMF(MF, SVLocations, SVASpecs,
                         TargetMFAM.getResult<llvm::SlotIndexesAnalysis>(MF));
  }

  /// Partial-callgraph SVS handoff. Wrap the last call in every MBB
  /// with the V0-courier protocol (BlockSVS.emitCodeToLoadSVA /
  /// emitCodeToStoreSVA around the call site into a
  /// VGPRStateValueArrayStorage(V0)), at the sites captured above.
  LLVM_DEBUG(luthier::dbgs()
             << "[TargetModulePatcherPass] === "
                "Emit Partial-Callgraph SVS Handoff Wraps ===\n");
  for (llvm::Function &F : TargetModule) {
    if (F.isDeclaration())
      continue;
    llvm::MachineFunction &MF =
        TargetFAM.getResult<llvm::MachineFunctionAnalysis>(F).getMF();
    // \c handOffSVA / \c pickOffSVA emit through \c createSCCSafeSequenceOfMIs,
    // which calls \c MachineBasicBlock::splitAt — that helper walks successor
    // live-ins and asserts \c hasTracksLiveness(). By this point in the
    // pipeline PEI has cleared \c TracksLiveness on every MF, so temporarily
    // reinstate the property while the handoff wraps are emitted. The bits
    // written here are already stale (post-RA), so no downstream pass reads
    // them — this only silences the split-time assertion.
    const bool HadTracksLiveness =
        MF.getProperties().hasTracksLiveness();
    if (!HadTracksLiveness)
      MF.getProperties().set(
          llvm::MachineFunctionProperties::Property::TracksLiveness);
    emitPartialCallgraphSVSHandoffWraps(MF, HandoffPlans[&MF], SVASpecs);
    if (!HadTracksLiveness)
      MF.getProperties().reset(
          llvm::MachineFunctionProperties::Property::TracksLiveness);
  }

  // Emit the kernel prologue (extended kernarg ABI, instrumentation stack V#,
  // and kernarg spills into SVA lanes) at the initial-entry kernel's first instruction, when
  // there is one. \c InitialEntryKernelMF is null if the target module's
  // initial entry point is a device function rather than a kernel — no
  // kernel prologue is emitted in that case. Other target functions (the
  // helpers cloned in later during Phase B.1) never need this setup
  // either, so the pass emits at most one prologue per invocation.
  LLVM_DEBUG(luthier::dbgs() << "[TargetModulePatcherPass] === Phase A.2: "
                                "emitInitialEntryKernelSetup ===\n");
  if (InitialEntryKernelMF) {
    SVAKernelSetupInfo InitialEntryKernelInfo =
        computeInitialEntryKernelSVAInfo(*InitialEntryKernelMF, IModule, IFAM,
                                         IPIP, IPLiveness);
    if (auto Err = emitInitialEntryKernelSetup(*InitialEntryKernelMF,
                                               InitialEntryKernelInfo,
                                               SVLocations, SVASpecs)) {
      Ctx.emitError(llvm::toString(std::move(Err)));
      return llvm::PreservedAnalyses::none();
    }
  } else {
    LLVM_DEBUG(luthier::dbgs() << "[TargetModulePatcherPass]   no "
                                  "initial-entry kernel; skipping prologue\n");
  }

  // ============= Phase B: Target Patching ===============================
  //
  // Step 1: Clone IModule globals + non-payload non-hook Functions into
  // the target module. The returned VMap is used by the inliner so
  // cross-module operands resolve. Helper MFs are constructed in the
  // target FAM (via MachineFunctionAnalysis::run) and populated with
  // cloneMFInto, so they're visible to subsequent target-side loops
  // and to the asm printer's per-Function MF lookup.
  LLVM_DEBUG(luthier::dbgs() << "[TargetModulePatcherPass] === Phase B.1: "
                                "moveIModuleIntoTarget ===\n");
  // Record every function the instrumentation module defines (payloads,
  // hooks and helpers) before any of them are moved. Moving splices the IR
  // Functions into the target module rather than cloning them, so these
  // pointers stay valid and are used after Phase B.3 to strip the
  // instrumentation frames (see \c stripInstrumentationFrameObjects ).
  llvm::SmallVector<llvm::Function *, 16> InstrumentationFunctions;
  for (llvm::Function &F : IModule)
    if (!F.isDeclaration())
      InstrumentationFunctions.push_back(&F);

  llvm::ValueToValueMapTy VMap;
  if (auto Err =
          moveIModuleIntoTarget(IModule, TargetModule, IFAM, TargetFAM, VMap)) {
    Ctx.emitError(llvm::toString(std::move(Err)));
    return llvm::PreservedAnalyses::none();
  }

  // Step 3: Outline every injected payload behind an SI_CALL at its
  // target PATCHPOINT. Ordering:
  //   3a. Seed each touched target MF's MBB.liveins from the cached
  //       IPPredicatedLiveness so `scavengeSGPRPairAtSite`'s
  //       `LivePhysRegs::addLiveOuts` sees a correct successor-liveness
  //       union. The branch-relaxation phase later re-seeds; that pass
  //       is idempotent against a clean state.
  //   3b. Scavenge an SReg_64 pair for every PATCHPOINT up front (fail
  //       fast — no mutation yet).
  //   3c. Per payload: emit SI_CALL (+ callee-address materialization)
  //       at the PATCHPOINT (erasing the marker AND the extern-handle
  //       Function decl as a spec-mandated pair), move the payload MF
  //       ownership from IFAM to TargetFAM (moving the IR Function
  //       from IModule to TargetModule), and rewrite the payload's
  //       return terminators to jump back via the scavenged pair
  //       (Case A) or via an MCSymbol trampoline (Case B).
  LLVM_DEBUG(luthier::dbgs()
             << "[TargetModulePatcherPass] === Phase B.3: outline "
                "injected payloads via SI_CALL ===\n");

  // 3a. Seed liveins on every target MF that hosts a PATCHPOINT.
  // Mirrors TargetModuleBranchRelaxation's PMBB-seeded liveness setup —
  // one source of truth for target-module liveness across the whole
  // patcher.
  llvm::DenseSet<llvm::MachineFunction *> TargetMFsTouchedByPayloads;
  for (const auto &[InjectedPayloadFunc, InsertionPointMI] :
       IPIP.payload_mi()) {
    TargetMFsTouchedByPayloads.insert(InsertionPointMI->getMF());
  }
  for (llvm::MachineFunction *MF : TargetMFsTouchedByPayloads) {
    MF->getProperties().setTracksLiveness();
    for (llvm::MachineBasicBlock &MBB : *MF) {
      if (MBB.empty())
        continue;
      // Skip blocks that were introduced after IPCFG was built
      if (!IPCFG.contains(MBB))
        continue;
      const PredicatedMachineBasicBlock &PMBB =
          const_cast<IPPredicatedCFG &>(IPCFG).getPredMBB(MBB.front());
      // Seed liveins with the union of Active + Inactive PMBB live-ins
      const llvm::LivePhysRegs *ActiveLI =
          IPLiveness.getPMBBActiveLiveIns(PMBB);
      const llvm::LivePhysRegs *InactiveLI =
          IPLiveness.getPMBBInactiveLiveIns(PMBB);
      if (!ActiveLI && !InactiveLI)
        continue;
      MBB.clearLiveIns();
      if (ActiveLI)
        for (llvm::MCPhysReg R : *ActiveLI)
          MBB.addLiveIn(R);
      if (InactiveLI)
        for (llvm::MCPhysReg R : *InactiveLI)
          MBB.addLiveIn(R);
      MBB.sortUniqueLiveIns();
    }
    // The PMBB sets above describe the *application's* liveness; the SVA
    // storage is Luthier's and appears in neither. It is live across the
    // whole instrumented function by construction, and Phase A has already
    // emitted SVA reads and writes into these blocks, so seeding without it
    // leaves those with no reaching definition. Done in its own unguarded
    // walk: the loop above skips blocks the IPCFG does not know about and
    // blocks with no PMBB live-in sets, and those need the SVA storage
    // declared just as much. TargetModuleBranchRelaxation re-seeds the same
    // way later and restores these for the same reason.
    for (llvm::MachineBasicBlock &MBB : *MF) {
      bool Added = false;
      LLVM_DEBUG(luthier::dbgs()
                 << "[TargetModulePatcherPass]   SVS live-in seed: "
                 << llvm::printMBBReference(MBB) << " has "
                 << SVLocations.getStorageIntervals(MBB).size()
                 << " storage segment(s)\n");
      for (const StateValueStorageSegment &Seg :
           SVLocations.getStorageIntervals(MBB)) {
        llvm::SmallVector<llvm::MCRegister, 4> SVSRegs;
        Seg.getSVS().getAllStorageRegisters(SVSRegs);
        for (llvm::MCRegister R : SVSRegs)
          if (!MBB.isLiveIn(R)) {
            MBB.addLiveIn(R);
            Added = true;
          }
      }
      if (Added)
        MBB.sortUniqueLiveIns();
    }
  }

  // 3b. Scavenge SGPRs. Snapshotted into `ScavengedByPayload` before
  // any orchestration mutation so a scavenge failure aborts cleanly.
  // Each entry captures the SReg_64 pair the SI_CALL will use plus,
  // when $scc is live across the patchpoint, an extra SGPR_32 to spill
  // $scc into for the duration of the call-setup sequence.
  llvm::MapVector<llvm::Function *, ScavengedPatchpointRegs>
      ScavengedByPayload;
  for (const auto &[InjectedPayloadFunc, InsertionPointMI] :
       IPIP.payload_mi()) {
    auto ScavOrErr =
        scavengeSGPRsAtSite(*InsertionPointMI, SVLocations, IPCFG, IPLiveness);
    if (!ScavOrErr) {
      Ctx.emitError(llvm::toString(ScavOrErr.takeError()));
      return llvm::PreservedAnalyses::none();
    }
    ScavengedByPayload[InjectedPayloadFunc] = *ScavOrErr;
  }

  // 3c. Per-payload orchestration.
  unsigned PayloadCount = 0;
  for (const auto &[InjectedPayloadFunc, InsertionPointMI] :
       IPIP.payload_mi()) {
    ++PayloadCount;
    const ScavengedPatchpointRegs &Regs =
        ScavengedByPayload[InjectedPayloadFunc];
    const llvm::MCRegister SCCSave = Regs.SCCSave;

    auto *InjectedPayloadMFRes =
        IFAM.getCachedResult<llvm::MachineFunctionAnalysis>(
            *InjectedPayloadFunc);
    if (!InjectedPayloadMFRes) {
      Ctx.emitError(llvm::toString(LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
          "TargetModulePatcherPass: payload function '{0}' has no "
          "MachineFunction in the instrumentation module",
          InjectedPayloadFunc->getName()))));
      return llvm::PreservedAnalyses::none();
    }
    llvm::MachineFunction &PayloadMF = InjectedPayloadMFRes->getMF();

    // Emit the SI_CALL at the PATCHPOINT and capture the continuation
    // symbol before we mutate the payload MF (order matters: the setpc
    // rewrite Case-B branch uses this symbol). The helper also erases
    // the PATCHPOINT MI and the extern-handle Function decl atomically
    llvm::Function *ExternHandle =
        IPIP.getExternHandleFromInjectedPayload(*InjectedPayloadFunc);
    assert(ExternHandle && "every PATCHPOINT must have an associated payload");
    llvm::MCSymbol *ContSym = emitSICallAtPatchpoint(
        *InsertionPointMI, *InjectedPayloadFunc, *ExternHandle, Regs,
        SVASpecs);

    // Move the payload MF from IFAM to TargetFAM (and the IR Function
    // from IModule to TargetModule). After this call, PayloadMF is
    // owned by TargetFAM; the reference stays valid because splice
    // keeps the list node — and thus the Result's unique_ptr — in
    // place.
    if (auto Err = movePayloadMFIntoTarget(*InjectedPayloadFunc, TargetModule,
                                           IFAM, TargetFAM, VMap)) {
      Ctx.emitError(llvm::toString(std::move(Err)));
      return llvm::PreservedAnalyses::none();
    }

    // Hand the app's SGPR values back to the payload before anything in it
    // runs, so its own prologue sees the register state the target had at
    // the patch point and the borrowed SVA lanes are free again.
    if (Regs.NeedsSVASpill)
      emitPayloadEntrySGPRRestore(PayloadMF, Regs, SVASpecs);

    // Rewrite payload returns to land back at ContSym via Scav.
    if (auto Err = rewritePayloadReturn(PayloadMF, Regs, SVASpecs, ContSym,
                                        /*PreserveSCCInCaseB=*/bool(SCCSave))) {
      Ctx.emitError(llvm::toString(std::move(Err)));
      return llvm::PreservedAnalyses::none();
    }
  }
  LLVM_DEBUG(luthier::dbgs()
             << "[TargetModulePatcherPass]   Phase B.3 outlined "
             << PayloadCount << " payload(s)\n");

  // Every instrumentation MF now lives in the target module. Strip their
  // frames so they don't count towards the original kernel's private segment
  // size: the instrumentation stack lives in its own global-memory buffer (see
  // \c emitInitialEntryKernelSetup ), not in the wave's private segment.
  LLVM_DEBUG(luthier::dbgs() << "[TargetModulePatcherPass] === Strip "
                                "instrumentation frame objects ===\n");
  for (llvm::Function *F : InstrumentationFunctions) {
    if (F->getParent() != &TargetModule || F->isDeclaration())
      continue;
    if (auto *MFRes =
            TargetFAM.getCachedResult<llvm::MachineFunctionAnalysis>(*F))
      stripInstrumentationFrameObjects(MFRes->getMF());
  }

  /// Relax short branches in the target module that don't make their targets
  LLVM_DEBUG(luthier::dbgs() << "[TargetModulePatcherPass] === "
                                "Branch relaxation per kernel ===\n");
  for (llvm::Function &F : TargetModule) {
    if (F.isDeclaration() || !getFunctionEntryPoint(F).has_value())
      continue;
    llvm::MachineFunction &MF =
        TargetFAM.getResult<llvm::MachineFunctionAnalysis>(F).getMF();
    LLVM_DEBUG(luthier::dbgs()
               << "[TargetModulePatcherPass]   relaxer for function '"
               << F.getName() << "' (" << MF.size() << " MBB(s))\n");

    TargetModuleBranchRelaxation BR(IPCFG, IPLiveness, SVLocations, SVASpecs);
    LLVM_DEBUG(luthier::dbgs() << "[TargetModulePatcherPass]     running "
                                  "TargetModuleBranchRelaxation on '"
                               << F.getName() << "'\n");
    BR.run(MF);
    LLVM_DEBUG(luthier::dbgs() << "[TargetModulePatcherPass]     "
                                  "TargetModuleBranchRelaxation done for '"
                               << F.getName() << "'\n");
  }

  // Sanity-check: re-run the detector and hard-error if anything
  // remains out of range.
  LLVM_DEBUG(luthier::dbgs() << "[TargetModulePatcherPass] === Phase B.5: "
                                "post-relax out-of-range sanity check ===\n");
  llvm::SmallVector<OutOfRangeBranchRecord, 4> OutOfRange;
  for (llvm::Function &F : TargetModule) {
    if (F.isDeclaration() || !getFunctionEntryPoint(F).has_value())
      continue;
    detectOutOfRangeBranches(getTargetMF(F), OutOfRange);
  }
  if (!OutOfRange.empty()) {
    LLVM_DEBUG(luthier::dbgs()
               << "[TargetModulePatcherPass]   " << OutOfRange.size()
               << " branch(es) still over-range; failing\n");
    std::string Detail;
    llvm::raw_string_ostream OS(Detail);
    OS << "TargetModulePatcherPass: " << OutOfRange.size()
       << " branch(es) remain over-range after BranchRelaxationPass; "
       << "branches:";
    for (const auto &R : OutOfRange) {
      OS << "\n  - " << R.MF->getName() << " offset 0x";
      OS.write_hex(static_cast<uint64_t>(R.BranchOffset));
      OS << " → " << R.Target->getName() << " (delta " << R.Delta << " bytes)";
    }
    Ctx.emitError(llvm::toString(LUTHIER_MAKE_GENERIC_ERROR(Detail)));
    return llvm::PreservedAnalyses::none();
  }
  LLVM_DEBUG(luthier::dbgs() << "[TargetModulePatcherPass] run complete; "
                                "target module is patched and verified\n");


  // Preserve the outer MAM proxy so the Prototype adaptor doesn't
  // wipe every cached module-level analysis for both modules on the way out
  // — downstream consumers (notably the AsmPrinter driver) still need the
  // cached MachineFunctionAnalysis results for the target module we just
  // mutated.
  llvm::PreservedAnalyses PA = llvm::PreservedAnalyses::none();
  // The patcher clones globals into the target module, strips stale register
  // attributes and splices payload MIR into target MFs. It edits those MFs in
  // place — none are created or destroyed — so the cached
  // MachineFunctionAnalysis results stay live, which the asm printer scheduled
  // after this pass depends on. Prototype-level analyses are all dropped.
  PA.preserve<TargetModuleAnalysisManagerPrototypeProxy>();
  PA.preserve<TargetFunctionAnalysisManagerPrototypeProxy>();
  PA.preserve<TargetMachineFunctionAnalysisManagerPrototypeProxy>();
  PA.preserve<IModuleAnalysisManagerPrototypeProxy>();
  PA.preserve<IModuleFunctionAnalysisManagerPrototypeProxy>();
  PA.preserve<IModuleMachineFunctionAnalysisManagerPrototypeProxy>();
  return PA;
}

} // namespace luthier
