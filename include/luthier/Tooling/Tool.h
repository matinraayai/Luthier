//===-- Tool.h - Luthier Tool Trait -----------------------------*- C++ -*-===//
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
/// Defines the CRTP base class for standard Luthier instrumentation tools.
//===----------------------------------------------------------------------===//
#ifndef LUTHIER_TOOLING_TOOL_H
#define LUTHIER_TOOLING_TOOL_H

#include "luthier/Common/GenericLuthierError.h"
#include "luthier/Common/Singleton.h"
#include "luthier/PassPlugin/LuthierPassPlugin.h"
#include "luthier/Rocprofiler/HsaApiTableSnapshot.h"
#include "luthier/Rocprofiler/HsaApiTableWrapperInstaller.h"
#include "luthier/ToolCodeGen/IntrinsicProcessorRegistry.h"
#include "luthier/ToolCodeGen/ToolDeviceCodeOffloadParser.h"
#include "luthier/Tooling/InstrumentationPipelineTrait.h"
#include "luthier/Tooling/InstrumentedKernelLoaderAndLauncher.h"
#include "luthier/Tooling/LoadedCodeObjectCache.h"
#include "luthier/Tooling/PacketMonitorTrait.h"
#include <hsa/hsa_ext_amd.h>
#include <llvm/ADT/ArrayRef.h>
#include <llvm/Demangle/Demangle.h>
#include <llvm/IR/PassManager.h>
#include <llvm/Support/AMDHSAKernelDescriptor.h>
#include <llvm/Support/Error.h>
#include <llvm/Support/FormatVariadic.h>

namespace luthier {

/// \brief CRTP base for static HSA tools. Inherits the HIP fat-binary
/// registration slots and per-agent HSA executable state from
/// \c ToolDeviceCodeOffloadParser, and the per-process singleton identity
/// from \c Singleton<Derived>; composes the per-subsystem traits.
///
/// \c Singleton<Derived> is listed first so its subobject is constructed before
/// any trait and destroyed after all of them. Teardown safety itself does not
/// rely on this ordering: it comes from
/// \c Singleton<Derived>::destroyInstance(), which unpublishes the tool and
/// then waits for every in-flight \c withInstance() call to finish before
/// any destructor runs. A trait's HSA API-table interceptor therefore never
/// observes a half-destroyed tool.
///
/// \par Construction/teardown (see \c Singleton)
/// Because the trait constructors install HSA API-table interceptors that may
/// fire on runtime threads, an \c Tool must be constructed and destroyed via
/// \c createInstance and \c destroyInstance from inside \c rocprofiler's
/// configure callback.
///
/// Installed HSA API-table wrappers are NOT uninstalled at tool teardown;
/// uninstalling a wrapper the runtime may still call would cause a race
/// condition. Instead, every trait wrapper does its tool-specific work inside
/// \c Singleton<Derived>::withInstance(), which keeps the tool alive via a
/// reference count for the duration of the call. It becomes a forwarding
/// function once the tool has been destroyed.
///
/// \warning Inside a \c withInstance() callback, call HSA only through the
/// captured \e snapshot tables (the underlying, pre-interception function
/// pointers held by each trait, e.g. \c CoreApiSnapshot / \c AmdExtSnapshot),
/// \b never through the live (wrapped) API table. Call each snapshot's
/// \c forceTriggerApiTableCallback method to force initialize the snapshot
/// tables before using them if needed.
template <typename Derived>
class Tool
    : public Singleton<Derived>,
      public rocprofiler::HsaApiTableSnapshotTrait<Derived, ::CoreApiTable>,
      public rocprofiler::HsaApiTableSnapshotTrait<Derived, ::AmdExtTable>,
      public rocprofiler::HsaExtensionTableSnapshotTrait<
          Derived, HSA_EXTENSION_AMD_LOADER>,
      public rocprofiler::HsaApiTableWrapperInstallerTrait<Derived>,
      public LoadedCodeObjectCacheTrait<Derived>,
             public ToolDeviceCodeOffloadParserTrait<Derived>,
             public InstrumentedKernelLoaderAndLauncherTrait<Derived>,
             public InstrumentationPipelineTrait<Derived>,
             public PacketMonitorTrait<Derived> {
  using CoreSnapshotTrait =
      rocprofiler::HsaApiTableSnapshotTrait<Derived, ::CoreApiTable>;
  using AmdExtSnapshotTrait =
      rocprofiler::HsaApiTableSnapshotTrait<Derived, ::AmdExtTable>;
  using LoaderSnapshotTrait =
      rocprofiler::HsaExtensionTableSnapshotTrait<Derived,
                                                  HSA_EXTENSION_AMD_LOADER>;

public:
  hsa::ApiTableContainer<::CoreApiTable> getCoreTable() {
    return CoreSnapshotTrait::getSnapshot();
  }

  hsa::ApiTableContainer<::AmdExtTable> getAmdExtTable() {
    return AmdExtSnapshotTrait::getSnapshot();
  }

  /// Registers the rocprofiler-sdk callbacks of all the traits of the tool
  /// \details The snapshot callbacks are registered before any wrapper
  /// installation callback, so that they are invoked by rocprofiler-sdk
  /// before the wrappers are installed into the live HSA API table
  /// \note Must only be invoked during rocprofiler-sdk's configuration stage
  /// \param RocprofilerLib the rocprofiler-sdk \c DynamicLibrary instance
  /// used for registering callbacks with rocprofiler-sdk
  /// \return \c llvm::Error indicating whether the callbacks were registered
  /// successfully or not
  static llvm::Error
  registerRocprofilerCallbacks(const DynamicLibrary &RocprofilerLib) {
    if (auto Err = CoreSnapshotTrait::requestSnapshot(RocprofilerLib))
      return Err;
    if (auto Err = AmdExtSnapshotTrait::requestSnapshot(RocprofilerLib))
      return Err;
    if (auto Err = LoaderSnapshotTrait::requestSnapshot(RocprofilerLib))
      return Err;
    if (auto Err = LoadedCodeObjectCacheTrait<
            Derived>::registerRocprofilerCallbacks(RocprofilerLib))
      return Err;
    if (auto Err = InstrumentedKernelLoaderAndLauncherTrait<
            Derived>::registerRocprofilerCallbacks(RocprofilerLib))
      return Err;
    return PacketMonitorTrait<Derived>::registerRocprofilerCallbacks(
        RocprofilerLib);
  }

  Tool(typename Singleton<Derived>::CreationKey, llvm::Error &Err)
      : Singleton<Derived>(),
        LoadedCodeObjectCacheTrait<Derived>(getCoreTable(),
                                            LoaderSnapshotTrait::getSnapshot()),
        ToolDeviceCodeOffloadParserTrait<Derived>(Err),
        InstrumentedKernelLoaderAndLauncherTrait<Derived>(
            getCoreTable(), getAmdExtTable(),
            LoaderSnapshotTrait::getSnapshot()),
        InstrumentationPipelineTrait<Derived>(
            getCoreTable(), getAmdExtTable(),
            LoaderSnapshotTrait::getSnapshot()),
        PacketMonitorTrait<Derived>(getCoreTable(), getAmdExtTable(),
                                    LoaderSnapshotTrait::getSnapshot()) {}

  /// Convenience overload that takes a HIP host-shadow handle (the
  /// pointer used by HIP to reference a \c __device__ function from the
  /// host side, e.g. \c &MyTool::myHook) instead of a pre-resolved
  /// \c llvm::Function. Resolves the handle via \c resolvePayloadHandle,
  /// pulls the instrumentation module's \c FunctionAnalysisManager off
  /// \p PAM, then forwards to \c Prototype::createInjectedPayload. The
  /// handle is taken as a typed pointer so callers need not cast to
  /// \c void*.
  ///
  /// \param LaneMode how many lanes the payload body runs on. Defaults to
  /// \c PayloadLaneMode::AllActiveLanes , which leaves the application's
  /// \c EXEC mask untouched. \c PayloadLaneMode::SingleLane runs the body
  /// with <tt>EXEC = 1</tt>, spilling the app's \c EXEC into the SVA's
  /// exec-mask spill lanes on entry and restoring it on exit, and switches
  /// the preserve pass to whole-wave save/restore of every vector register
  /// the payload clobbers.
  template <typename T>
  llvm::Error createInjectedPayload(
      T *HostHandle, Prototype &P, PrototypeAnalysisManager &PAM,
      llvm::MachineInstr &TargetMI, llvm::ArrayRef<PayloadArg> Args = {},
      PayloadLaneMode LaneMode = PayloadLaneMode::AllActiveLanes) {
    auto Fn = this->template getLLVMHandle<llvm::Function>(
        P.getInstrumentationModule(), HostHandle);
    if (!Fn)
      return LUTHIER_MAKE_GENERIC_ERROR(
          llvm::formatv("Failed to find function handle {0:x}", HostHandle));
    llvm::FunctionAnalysisManager &IFAM =
        PAM.getResult<IModuleFunctionAnalysisManagerPrototypeProxy>(P)
            .getManager();
    return P.createInjectedPayload(*Fn, TargetMI, IFAM, Args, LaneMode)
        .takeError();
  }

  /// Lambda-taking companion of the above: resolves \p HostHandle to a
  /// \c llvm::Function, hands both the resolved hook and an \c IRBuilder
  /// pointing into the freshly-created payload body to \p Build. Use this
  /// when the payload needs arguments that must be materialized inside the
  /// payload's own function (e.g. \c luthier::readReg intrinsic calls),
  /// which cannot be prepared before the payload's BB exists.
  ///
  /// \param LaneMode how many lanes the payload body runs on; see the
  /// \p Args -taking overload above. \c PayloadLaneMode::SingleLane pins the
  /// body to one lane by way of \c ExecuteSingleLaneAttribute — \c EXEC is
  /// spilled to the SVA's exec-mask spill lanes, forced to 1 for the body,
  /// and restored afterwards, and clobbered vector registers are preserved
  /// whole-wave instead of only across the originally active lanes.
  template <typename T>
  llvm::Error createInjectedPayload(
      T *HostHandle, Prototype &P, PrototypeAnalysisManager &PAM,
      llvm::MachineInstr &TargetMI,
      llvm::function_ref<llvm::Error(llvm::Function &, llvm::IRBuilderBase &)>
          Build,
      PayloadLaneMode LaneMode = PayloadLaneMode::AllActiveLanes) {
    auto Fn = this->template getLLVMHandle<llvm::Function>(
        P.getInstrumentationModule(), HostHandle);
    if (!Fn)
      return LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
          "Failed to find the function associated with {0:x}", HostHandle));
    llvm::FunctionAnalysisManager &IFAM =
        PAM.getResult<IModuleFunctionAnalysisManagerPrototypeProxy>(P)
            .getManager();
    return P
        .createInjectedPayload(
            TargetMI, IFAM,
            [&](llvm::IRBuilderBase &Builder) -> llvm::Error {
              return Build(*Fn, Builder);
            },
            LaneMode)
        .takeError();
  }

  /// Bring the launcher's name-based device-global lookup into scope alongside
  /// the host-handle convenience overload below.
  using InstrumentedKernelLoaderAndLauncher::lookupGlobalVariable;

  /// Resolve a device-global host shadow handle (e.g. \c &MyTool::MyDeviceVar)
  /// to its \c hsa_executable_symbol_t inside the instrumented executable
  /// cached under <tt>(KD, Preset)</tt>. Converts the handle to its device
  /// symbol name via \c lookupHandleName, then forwards to the launcher. The
  /// handle is taken as a typed pointer so callers can pass \c &MyTool::Var
  /// directly.
  template <typename T>
  llvm::Expected<hsa_executable_symbol_t>
  lookupGlobalVariable(T *Handle, const llvm::amdhsa::kernel_descriptor_t *KD,
                       uint64_t Preset = 0) {
    auto Name = this->lookupHandleName(Handle);
    if (Name.empty())
      return LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
          "Failed to find the name associated with handle {0:x}", Handle));
    return InstrumentedKernelLoaderAndLauncher::lookupGlobalVariable(Name, KD,
                                                                     Preset);
  }
};

} // namespace luthier

#endif // LUTHIER_TOOLING_TOOL_H
