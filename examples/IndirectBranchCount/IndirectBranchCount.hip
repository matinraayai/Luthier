//===-- IndirectBranchCount.hip - Indirect Branch Count -------*- C++ -*-===//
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
/// An example Luthier tool that counts the indirect jumps (\c S_SETPC_B64 /
/// \c S_SETPC_B64_return) and indirect calls (\c S_SWAPPC_B64) executed by
/// an application. Every basic block whose terminating instruction is one of
/// these gets a payload, run in single-lane mode, that increments one of two
/// \c __managed__ counters once per wavefront.
//===----------------------------------------------------------------------===//

#include <SIInstrInfo.h>
#include <chrono>
#include <hip/hip_runtime.h>
#include <hsa/hsa_ext_amd.h>
#include <llvm/CodeGen/MachineModuleInfo.h>
#include <llvm/CodeGen/MachinePassManager.h>
#include <llvm/Demangle/Demangle.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/PassManager.h>
#include <llvm/MC/TargetRegistry.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Passes/StandardInstrumentations.h>
#include <llvm/Support/CommandLine.h>
#include <llvm/Support/FormatVariadic.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/PrettyStackTrace.h>
#include <llvm/Support/Signals.h>
#include <llvm/Support/SmallVectorMemoryBuffer.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Support/ManagedStatic.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Target/TargetMachine.h>
#include <llvm/Transforms/Utils/ModuleUtils.h>
#include <luthier/Common/Debug.h>
#include <luthier/Common/ErrorCheck.h>
#include <luthier/Common/Stacktrace.h>
#include <luthier/HSA/Agent.h>
#include <luthier/HSA/AqlPacket.h>
#include <luthier/HSA/HsaError.h>
#include <luthier/HSA/ISA.h>
#include <luthier/Tooling/Tool.h>
#include <luthier/Tooling/HsaMemoryAllocationAccessor.h>
#include <luthier/Intrinsic/Intrinsics.h>
#include <luthier/LLVM/CodeGenHelpers.h>
#include <luthier/LLVM/streams.h>
#include <luthier/Rocprofiler/ApiTableSnapshot.h>
#include <luthier/Rocprofiler/RocprofilerSdkLibrary.h>
#include <luthier/ToolCodeGen/CodeDiscoveryPass.h>
#include <luthier/ToolCodeGen/EntryPoint.h>
#include <luthier/ToolCodeGen/FunctionAnnotations.h>
#include <luthier/ToolCodeGen/IPPredicatedCFG.h>
#include <luthier/ToolCodeGen/InitialEntryPointAnalysis.h>
#include <luthier/ToolCodeGen/InitialExecutionPointAnalysis.h>
#include <luthier/ToolCodeGen/InjectedPayloadAndInstPointAnalysis.h>
#include <luthier/ToolCodeGen/InstructionTracesAnalysis.h>
#include <luthier/ToolCodeGen/MemoryAllocationAccessor.h>
#include <luthier/ToolCodeGen/MetadataParserAnalysis.h>
#include <luthier/ToolCodeGen/PrototypeCallGraph.h>
#include <memory>
#include <mutex>

#undef DEBUG_TYPE
#define DEBUG_TYPE "luthier-indirect-branch-count-tool"

struct IndirectBranchCountTool
    : public luthier::Tool<IndirectBranchCountTool, llvm::MachineFunction> {
  using Tool::Tool;

  /// Number of indirect jumps (\c S_SETPC_B64 and \c S_SETPC_B64_return)
  /// executed by the running kernel, counted once per wavefront.
  __attribute__((managed)) static uint64_t IndirectJumpCounter;

  /// Number of indirect calls (\c S_SWAPPC_B64) executed by the running
  /// kernel, counted once per wavefront.
  __attribute__((managed)) static uint64_t IndirectCallCounter;

  /// Payload for indirect jumps. Injected in
  /// \c luthier::PayloadLaneMode::SingleLane , so exactly one lane of the
  /// wavefront executes the increment.
  __attribute__((device, used)) static void countIndirectJump();

  /// Payload for indirect calls. Injected in
  /// \c luthier::PayloadLaneMode::SingleLane , so exactly one lane of the
  /// wavefront executes the increment.
  __attribute__((device, used)) static void countIndirectCall();

  /// Per-tool CLI options.
  struct Options {
    llvm::cl::OptionCategory Cat{"Indirect Branch Count Tool Options"};

    llvm::cl::opt<unsigned> KernelBeginInterval{
        "kernel-begin-interval",
        llvm::cl::desc("Beginning of the kernel interval to apply "
                       "instrumentation, inclusive"),
        llvm::cl::init(0), llvm::cl::NotHidden, llvm::cl::cat(Cat)};

    llvm::cl::opt<unsigned> KernelEndInterval{
        "kernel-end-interval",
        llvm::cl::desc(
            "End of the kernel interval to apply instrumentation, exclusive"),
        llvm::cl::init(std::numeric_limits<unsigned>::max()),
        llvm::cl::NotHidden, llvm::cl::cat(Cat)};

  } Opts;

  /// Mutex to force serialize the launch of the kernels so that only a single
  /// instrumented kernel is using the counters at the same time.
  std::recursive_mutex Mutex;

  /// Instrumentation stack reused across every instrumented launch; created
  /// on the first one, once HSA is up.
  std::unique_ptr<luthier::InstrumentationStack> InstrStack;

  /// Number of kernels dispatched so far.
  uint32_t NumKernelLaunched = 0;

  /// Cumulative indirect jump count across all observed kernel dispatches.
  uint64_t TotalNumIndirectJumps = 0;

  /// Cumulative indirect call count across all observed kernel dispatches.
  uint64_t TotalNumIndirectCalls = 0;

  //===---------------------------------------------------------------===//
  // PacketMonitorTrait callback. Called for every AQL packet submitted
  // on any intercepted queue.
  //===---------------------------------------------------------------===//
  void onPackets(const hsa_queue_t &Queue, uint64_t PacketIdx,
                 llvm::ArrayRef<luthier::hsa::AqlPacket> Packets,
                 hsa_amd_queue_intercept_packet_writer PacketWriter);

  //===---------------------------------------------------------------===//
  // InjectedPayloadCreationPass callback. Invoked by the
  // InstrumentationPMDriver for each MachineFunction in the discovered
  // target module.
  //===---------------------------------------------------------------===//

  llvm::PreservedAnalyses run(luthier::Prototype &P,
                              luthier::PrototypeAnalysisManager &PAM);

  /// Reads the device-side value of the managed variable with host handle
  /// \p Handle in the instrumented executable of \p KD into \p Out, then
  /// zeroes it for the next dispatch.
  llvm::Error readAndResetManagedCounter(
      uint64_t *Handle, const llvm::amdhsa::kernel_descriptor_t *KD,
      uint64_t &Out);
};

__attribute__((managed)) uint64_t IndirectBranchCountTool::IndirectJumpCounter =
    0;
__attribute__((managed)) uint64_t IndirectBranchCountTool::IndirectCallCounter =
    0;

__attribute__((device, used)) void IndirectBranchCountTool::countIndirectJump() {
  atomicAdd(&IndirectBranchCountTool::IndirectJumpCounter, 1ULL);
}

__attribute__((device, used)) void IndirectBranchCountTool::countIndirectCall() {
  atomicAdd(&IndirectBranchCountTool::IndirectCallCounter, 1ULL);
}

LUTHIER_DEFINE_TOOL_OFFLOAD_PARSER_HANDLES(IndirectBranchCountTool)

static luthier::DynamicLibrary *RocprofilerLib{nullptr};
static luthier::rocprofiler::HsaApiTableSnapshot<::CoreApiTable>
    *CoreApiSnapshot{nullptr};
static luthier::rocprofiler::HsaApiTableSnapshot<::AmdExtTable> *AmdExtSnapshot{
    nullptr};
static luthier::rocprofiler::HsaExtensionTableSnapshot<HSA_EXTENSION_AMD_LOADER>
    *LoaderSnapshot{nullptr};

//===----------------------------------------------------------------------===//
// IndirectBranchCountTool::runInstrumentationPass
//===----------------------------------------------------------------------===//

llvm::PreservedAnalyses
IndirectBranchCountTool::run(luthier::Prototype &P,
                    luthier::PrototypeAnalysisManager &PAM) {
  llvm::Module &IModule = P.getInstrumentationModule();

  // A device-function prototype is a callee the runtime resolver brought up
  // for an already-instrumented kernel, and its code object is loaded under
  // that kernel's. The tool's device globals belong to the kernel's code
  // object: the counters are where its payloads already accumulate and where the
  // host reads the total back from. Defining second copies of the counters here would
  // give this callee its own counters — instructions it executes would go
  // missing from the total — and the load fails outright anyway
  // (\c HSA_STATUS_ERROR_VARIABLE_ALREADY_DEFINED) once the loader defines the
  // enclosing kernel's copy into this executable.
  //
  // So demote them to declarations and let the loader bind them, exactly as
  // \c PatchPCUsagesPass does for its resolver-table globals. Clearing
  // \c dso_local is the part that matters for codegen: this runs before the
  // instrumentation module's ISel, so ISel then picks GOT-indirect addressing
  // by itself instead of the direct amdgpu-rel32 sequence, which cannot
  // reference a symbol this object does not define.
  {
    auto &TargetMAM =
        PAM.getResult<luthier::TargetModuleAnalysisManagerPrototypeProxy>(P)
            .getManager();
    const luthier::EntryPoint EP =
        TargetMAM.getResult<luthier::InitialEntryPointAnalysis>(
                     P.getTargetModule())
            .getInitialEntryPoint();
    if (!EP.isKernel()) {
      // Every externally-visible device global the tool's module defines is
      // one the enclosing kernel's code object already defines — the counters,
      // the parser trait's \c DeviceCodeMarker pair, and the HIP per-TU
      // \c __hip_cuid_* markers alike — so demote all of them rather than
      // naming them one at a time. Local globals are private to this object
      // and cannot collide, and the \c llvm.* metadata globals are not real
      // definitions. \c PatchPCUsagesPass runs after this and re-establishes
      // its seed globals as local definitions, which is what they have to be.
      llvm::SmallPtrSet<llvm::Constant *, 8> Externalized;
      for (llvm::GlobalVariable &GV : IModule.globals()) {
        if (GV.isDeclaration() || GV.hasLocalLinkage() ||
            GV.getName().starts_with("llvm."))
          continue;
        GV.setInitializer(nullptr);
        GV.setLinkage(llvm::GlobalValue::ExternalLinkage);
        GV.setVisibility(llvm::GlobalValue::DefaultVisibility);
        GV.setDSOLocal(false);
        Externalized.insert(&GV);
      }
      llvm::removeFromUsedLists(IModule, [&](llvm::Constant *C) {
        return C && Externalized.contains(C->stripPointerCasts());
      });
    }
  }

  P.forEachTargetMF(PAM, [&](llvm::MachineFunction &MF) {
    for (auto &MBB : MF) {
      // The instruction terminating the block.
      auto LastIt = MBB.getLastNonDebugInstr();
      if (LastIt == MBB.end())
        continue;
      llvm::MachineInstr &MI = *LastIt;

      void (*Payload)() = nullptr;
      switch (MI.getOpcode()) {
      case llvm::AMDGPU::S_SETPC_B64:
      case llvm::AMDGPU::S_SETPC_B64_return:
        Payload = &IndirectBranchCountTool::countIndirectJump;
        break;
      case llvm::AMDGPU::S_SWAPPC_B64:
        Payload = &IndirectBranchCountTool::countIndirectCall;
        break;
      default:
        continue;
      }
      LUTHIER_REPORT_FATAL_ON_ERROR(this->createInjectedPayload(
          Payload, P, PAM, MI, llvm::ArrayRef<luthier::PayloadArg>{},
          luthier::PayloadLaneMode::SingleLane));
    }
  });
  llvm::PreservedAnalyses PA = llvm::PreservedAnalyses::none();
  // Payload creation only adds functions to the instrumentation module and
  // attaches instrumentation-point metadata to target MIs. No MachineFunction
  // is created or destroyed, so every cached MachineFunctionAnalysis result —
  // including the lifted target MIR this pass just walked — stays valid.
  PA.preserve<luthier::TargetModuleAnalysisManagerPrototypeProxy>();
  PA.preserve<luthier::TargetFunctionAnalysisManagerPrototypeProxy>();
  PA.preserve<luthier::TargetMachineFunctionAnalysisManagerPrototypeProxy>();
  PA.preserve<luthier::IModuleAnalysisManagerPrototypeProxy>();
  PA.preserve<luthier::IModuleFunctionAnalysisManagerPrototypeProxy>();
  PA.preserve<luthier::IModuleMachineFunctionAnalysisManagerPrototypeProxy>();
  // Abandon the IPIP and callgraph because we had to calcluate them in code
  // discovery
  PA.abandon<luthier::InjectedPayloadAndInstPointAnalysis>();
  PA.abandon<luthier::PrototypeCallGraphAnalysis>();
  return PA;
}

//===----------------------------------------------------------------------===//
// IndirectBranchCountTool::readAndResetManagedCounter
//===----------------------------------------------------------------------===//

llvm::Error IndirectBranchCountTool::readAndResetManagedCounter(
    uint64_t *Handle, const llvm::amdhsa::kernel_descriptor_t *KD,
    uint64_t &Out) {
  const auto Core = ::CoreApiSnapshot->getTable();
  // On the host, the address of a managed variable is its registered handle.
  // It resolves to the variable's base symbol in the instrumented executable;
  // the loader stores there a pointer to the host-coherent storage it
  // allocated for this executable's copy of the variable.
  hsa_executable_symbol_t Sym;
  LUTHIER_RETURN_ON_ERROR(this->lookupGlobalVariable(Handle, KD).moveInto(Sym));
  uint64_t SymAddr = 0;
  LUTHIER_RETURN_ON_ERROR(
      luthier::hsa::executableSymbolGetAddress(Core, Sym).moveInto(SymAddr));
  uint64_t *Storage = nullptr;
  LUTHIER_RETURN_ON_ERROR(LUTHIER_HSA_CALL_ERROR_CHECK(
      Core.callFunction<hsa_memory_copy>(
          &Storage, reinterpret_cast<void *>(SymAddr), sizeof(Storage)),
      "Failed to read the managed counter's storage pointer."));
  if (!Storage)
    return LUTHIER_MAKE_GENERIC_ERROR(
        "Managed counter has no storage in the instrumented executable.");
  // The kernel has completed; its writes are visible in the host-coherent
  // storage.
  Out = __atomic_exchange_n(Storage, 0, __ATOMIC_ACQ_REL);
  return llvm::Error::success();
}

//===----------------------------------------------------------------------===//
// IndirectBranchCountTool::onPackets
//===----------------------------------------------------------------------===//

void IndirectBranchCountTool::onPackets(
    const hsa_queue_t &Queue, uint64_t,
    llvm::ArrayRef<luthier::hsa::AqlPacket> Packets,
    hsa_amd_queue_intercept_packet_writer PacketWriter) {
  std::vector<luthier::hsa::AqlPacket> AppPackets(Packets.begin(),
                                                  Packets.end());
  for (auto &Packet : AppPackets) {
    auto *DispatchPacket = Packet.asKernelDispatch();
    if (!DispatchPacket) {
      PacketWriter(&Packet, 1);
      continue;
    }

    std::lock_guard<std::recursive_mutex> Lock(Mutex);

    const auto Core = ::CoreApiSnapshot->getTable();
    const auto AmdExt = ::AmdExtSnapshot->getTable();

    const bool ActiveRegion = NumKernelLaunched >= Opts.KernelBeginInterval &&
                              NumKernelLaunched < Opts.KernelEndInterval;

    const auto *OriginalKD =
        reinterpret_cast<const llvm::amdhsa::kernel_descriptor_t *>(
            DispatchPacket->kernel_object);

    if (ActiveRegion) {
      // Instrument and load the kernel on its first dispatch.
      const auto *KD = OriginalKD;
      if (!this->isInstrumented(KD, 0)) {
        std::unique_ptr<llvm::MemoryBuffer> ObjBuf;
        LUTHIER_REPORT_FATAL_ON_ERROR(
            this->runInstrumentationPipelineForDispatch(*KD).moveInto(ObjBuf));
        LUTHIER_REPORT_FATAL_ON_ERROR(
            this->loadInstrumented(std::move(ObjBuf), KD, 0).takeError());
      }
      if (!InstrStack) {
        llvm::Error StackErr = llvm::Error::success();
        InstrStack = std::make_unique<luthier::InstrumentationStack>(
            *::CoreApiSnapshot, *::AmdExtSnapshot, StackErr);
        LUTHIER_REPORT_FATAL_ON_ERROR(std::move(StackErr));
      }
      LUTHIER_REPORT_FATAL_ON_ERROR(this->launchInstrumented(
          *DispatchPacket, Queue, PacketWriter, *InstrStack,
          [](hsa_signal_t) { return llvm::Error::success(); }));
    } else {
      bool MustDestroySignalAfterLaunch = false;
      if (DispatchPacket->completion_signal.handle == 0) {
        LUTHIER_REPORT_FATAL_ON_ERROR(LUTHIER_HSA_CALL_ERROR_CHECK(
            AmdExt.callFunction<&::AmdExtTable::hsa_amd_signal_create_fn>(
                0, 0, nullptr, 0, &DispatchPacket->completion_signal),
            "Failed to create a signal for the dispatch packet."));
        MustDestroySignalAfterLaunch = true;
      }
      const hsa_signal_value_t SignalValue =
          Core.callFunction<&::CoreApiTable::hsa_signal_load_scacquire_fn>(
              DispatchPacket->completion_signal);
      constexpr auto Timeout =
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::seconds{300})
              .count();
      PacketWriter(DispatchPacket, 1);
      const hsa_signal_value_t CurrentSignal =
          Core.callFunction<&::CoreApiTable::hsa_signal_wait_relaxed_fn>(
              DispatchPacket->completion_signal, HSA_SIGNAL_CONDITION_LT,
              SignalValue, Timeout, HSA_WAIT_STATE_ACTIVE);
      if (CurrentSignal >= SignalValue)
        llvm::report_fatal_error(
            llvm::formatv("Wait timeout reached for signal handle {0:x}",
                          DispatchPacket->completion_signal.handle));
      if (MustDestroySignalAfterLaunch) {
        LUTHIER_REPORT_FATAL_ON_ERROR(LUTHIER_HSA_CALL_ERROR_CHECK(
            Core.callFunction<&::CoreApiTable::hsa_signal_destroy_fn>(
                DispatchPacket->completion_signal),
            "Failed to destroy the dispatch packet's completion signal."));
      }
    }

    // Read both counters back from the instrumented executable and reset
    // them for the next dispatch.
    if (ActiveRegion) {
      uint64_t NumJumps = 0, NumCalls = 0;
      LUTHIER_REPORT_FATAL_ON_ERROR(readAndResetManagedCounter(
          &IndirectBranchCountTool::IndirectJumpCounter, OriginalKD,
          NumJumps));
      LUTHIER_REPORT_FATAL_ON_ERROR(readAndResetManagedCounter(
          &IndirectBranchCountTool::IndirectCallCounter, OriginalKD,
          NumCalls));
      TotalNumIndirectJumps += NumJumps;
      TotalNumIndirectCalls += NumCalls;
    }

    NumKernelLaunched++;
  }
}

//===----------------------------------------------------------------------===//
// rocprofiler-sdk init / fini
//===----------------------------------------------------------------------===//

namespace luthier {

static void atToolFini(void *) {
  static std::once_flag Once{};
  std::call_once(Once, []() {
    IndirectBranchCountTool::withInstance([](IndirectBranchCountTool &T) {
      luthier::errs() << "Total indirect jumps executed: "
                      << T.TotalNumIndirectJumps << "\n"
                      << "Total indirect calls executed: "
                      << T.TotalNumIndirectCalls << "\n";
    });
    IndirectBranchCountTool::destroyInstance();
    llvm::llvm_shutdown();
    delete LoaderSnapshot;
    LoaderSnapshot = nullptr;
    delete AmdExtSnapshot;
    AmdExtSnapshot = nullptr;
    delete CoreApiSnapshot;
    CoreApiSnapshot = nullptr;
    delete RocprofilerLib;
    RocprofilerLib = nullptr;
    luthier::finalizeStreams();
  });
}

static void atToolFini() { atToolFini(nullptr); }

// Signal-handler-safe variant. `atToolFini` calls `destroyInstance()`, which
// asserts that no `withInstance()` reference is live on the current thread.
// Fatal errors raised from inside `onPackets` (e.g. the kernel-dispatch wait
// timeout) fire the signal handler on the same thread that already holds a
// `withInstance()` reference, so calling the full `atToolFini` there trips
// the assertion in debug builds. Instead just flush the totals via
// `withInstance` (safe under recursion) and finalize streams; the process is
// aborting anyway, so leaking the snapshots is fine.
static void atToolFatalSignal(void *) {
  IndirectBranchCountTool::withInstance([](IndirectBranchCountTool &T) {
    luthier::errs() << "Total indirect jumps executed: "
                    << T.TotalNumIndirectJumps << "\n"
                    << "Total indirect calls executed: "
                    << T.TotalNumIndirectCalls << "\n";
  });
  llvm::llvm_shutdown();
  luthier::finalizeStreams();
}

static void atToolInit(void *) {
  static std::once_flag Once{};
  std::call_once(Once, [] {
    luthier::initializeStreams();
    luthier::errs() << "Indirect branch counter tool is launching.\n";
    std::atexit(atToolFini);

    llvm::Error Err = llvm::Error::success();
    auto RocprofilerLibOrErr =
        luthier::rocprofiler::openRocprofilerSdkLibrary();
    if (!RocprofilerLibOrErr)
      llvm::report_fatal_error(RocprofilerLibOrErr.takeError());
    RocprofilerLib =
        new luthier::DynamicLibrary(std::move(*RocprofilerLibOrErr));

    CoreApiSnapshot =
        new luthier::rocprofiler::HsaApiTableSnapshot<::CoreApiTable>(
            *RocprofilerLib, Err);
    if (Err)
      llvm::report_fatal_error(std::move(Err));
    AmdExtSnapshot =
        new luthier::rocprofiler::HsaApiTableSnapshot<::AmdExtTable>(
            *RocprofilerLib, Err);
    if (Err)
      llvm::report_fatal_error(std::move(Err));
    LoaderSnapshot = new luthier::rocprofiler::HsaExtensionTableSnapshot<
        HSA_EXTENSION_AMD_LOADER>(*RocprofilerLib, Err);
    if (Err)
      llvm::report_fatal_error(std::move(Err));

    LLVMInitializeAMDGPUTarget();
    LLVMInitializeAMDGPUTargetInfo();
    LLVMInitializeAMDGPUTargetMC();
    LLVMInitializeAMDGPUDisassembler();
    LLVMInitializeAMDGPUAsmParser();
    LLVMInitializeAMDGPUAsmPrinter();
    LLVMInitializeAMDGPUTargetMCA();

    IndirectBranchCountTool::createInstance(*RocprofilerLib, *CoreApiSnapshot,
                                   *AmdExtSnapshot, *LoaderSnapshot, Err);
    if (Err)
      llvm::report_fatal_error(std::move(Err));

    const auto Argv = "";
    luthier::registerDebugCLOptions();
    LUTHIER_REPORT_FATAL_ON_ERROR(LUTHIER_GENERIC_ERROR_CHECK(
        llvm::cl::ParseCommandLineOptions(
            1, &Argv, "Luthier ROCm Indirect Branch Counter Tool", &luthier::errs(),
            nullptr, "LUTHIER_ARGS"),
        "Failed to parse the command line arguments."));
    llvm::EnablePrettyStackTrace();
    luthier::printStackTraceOnFatalSignal();
    llvm::setBugReportMsg("PLEASE submit a bug report to "
                          "https://github.com/matinraayai/Luthier/issues/ and "
                          "include the crash error message and backtrace.\n");
    llvm::sys::AddSignalHandler(atToolFatalSignal, nullptr);
  });
}

} // namespace luthier

extern "C" __attribute__((used)) rocprofiler_tool_configure_result_t *
rocprofiler_configure(uint32_t Version, const char *RuntimeVersion,
                      uint32_t Priority, rocprofiler_client_id_t *ClientID) {
  luthier::atToolInit(nullptr);

  LLVM_DEBUG(const uint32_t RocProfVerMajor = Version / 10000;
             const uint32_t RocProfVerMinor = (Version % 10000) / 100;
             const uint32_t RocProfVerPatch = Version % 100;
             llvm::dbgs() << "Registering Luthier tool with rocprofiler-sdk.\n";
             llvm::dbgs() << "Rocprofiler-sdk version: " << RocProfVerMajor
                          << "." << RocProfVerMinor << "." << RocProfVerPatch
                          << " (" << RuntimeVersion << ")\n";
             llvm::dbgs() << "Tool priority: " << Priority << ";\n";);
  ClientID->name = "Luthier Indirect Branch Counter tool";

  static auto Cfg = rocprofiler_tool_configure_result_t{
      sizeof(rocprofiler_tool_configure_result_t), nullptr,
      &luthier::atToolFini, nullptr};
  return &Cfg;
}
