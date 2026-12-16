//===-- InstrCount.hip - Instruction Count Example -------------*- C++ -*-===//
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
/// Overhead-measurement variant of the instruction counter tool: instruments
/// kernels exactly like InstrCount, but per dispatch it only swaps in the
/// instrumented kernel, submits it and waits for it — no symbol lookups and no
/// counter readback. Host time spent in each stage is reported at exit.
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
#define DEBUG_TYPE "luthier-instr-counter-tool"

/// TEMPORARY (profiling): hard-coded; 1 sets MODE.DISABLE_PERF at the entry of
/// every instrumented kernel.
#define LUTHIER_PERF_OFF_AT_KERNEL_START 0

struct InstrCountTool
    : public luthier::Tool<InstrCountTool, llvm::MachineFunction> {
  using Tool::Tool;

  /// TEMPORARY (profiling): sets MODE.DISABLE_PERF so the wave's SQ perf
  /// counters stay off until a profiled region turns them back on.
  __attribute__((device, used)) static void disablePerfCounters();

  /// Per-tool CLI options. 
  struct Options {
    llvm::cl::OptionCategory Cat{"Instruction Count Tool Options"};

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

    llvm::cl::opt<bool> DemangleKernelNames{
        "demangle-kernel-names",
        llvm::cl::desc("Whether to demangle kernel names before printing"),
        llvm::cl::init(true), llvm::cl::NotHidden, llvm::cl::cat(Cat)};

  } Opts;

  /// Mutex to force serialize the launch of the kernels.
  std::recursive_mutex Mutex;

  /// Number of kernels dispatched so far.
  uint32_t NumKernelLaunched = 0;

  /// Host time per stage of \c onPackets, in nanoseconds.
  struct StageTimes {
    uint64_t Instrument = 0;   ///< pipeline + load on the first dispatch
    uint64_t StackSetup = 0;   ///< InstrumentationStack construction (once)
    uint64_t Launch = 0;       ///< launchInstrumented setup before submission
    uint64_t Wait = 0;         ///< submission to return: kernel + teardown
    uint64_t Total = 0;        ///< whole per-dispatch handling
    uint64_t NumInstrumented = 0;
  } Times;

  /// Instrumentation stack reused across every instrumented launch; created
  /// on the first one, once HSA is up.
  std::unique_ptr<luthier::InstrumentationStack> InstrStack;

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
};

__attribute__((device, used)) void InstrCountTool::disablePerfCounters() {
  // hwreg(HW_REG_MODE, 26, 1) = MODE.DISABLE_PERF on GFX9.
  __builtin_amdgcn_s_setreg(1 | (26 << 6) | (0 << 11), 1);
}

LUTHIER_DEFINE_TOOL_OFFLOAD_PARSER_HANDLES(InstrCountTool)

static luthier::DynamicLibrary *RocprofilerLib{nullptr};
static luthier::rocprofiler::HsaApiTableSnapshot<::CoreApiTable>
    *CoreApiSnapshot{nullptr};
static luthier::rocprofiler::HsaApiTableSnapshot<::AmdExtTable> *AmdExtSnapshot{
    nullptr};
static luthier::rocprofiler::HsaExtensionTableSnapshot<HSA_EXTENSION_AMD_LOADER>
    *LoaderSnapshot{nullptr};

//===----------------------------------------------------------------------===//
// InstrCountTool::runInstrumentationPass
//===----------------------------------------------------------------------===//

llvm::PreservedAnalyses
InstrCountTool::run(luthier::Prototype &P,
                    luthier::PrototypeAnalysisManager &PAM) {
  // TEMPORARY (profiling): turn the wave's SQ perf counters off at the very
  // first instruction of the instrumented kernel.
  if (LUTHIER_PERF_OFF_AT_KERNEL_START) {
    P.forEachTargetMF(PAM, [&](llvm::MachineFunction &MF) {
      if (MF.getFunction().getCallingConv() ==
              llvm::CallingConv::AMDGPU_KERNEL &&
          !MF.empty() && !MF.front().empty()) {
        LUTHIER_REPORT_FATAL_ON_ERROR(this->createInjectedPayload(
            reinterpret_cast<const void *>(
                &InstrCountTool::disablePerfCounters),
            P, PAM, MF.front().front(),
            llvm::ArrayRef<luthier::PayloadArg>{}));
      }
    });
  }
  return llvm::PreservedAnalyses::all();
}

//===----------------------------------------------------------------------===//
// InstrCountTool::onPackets
//===----------------------------------------------------------------------===//

void InstrCountTool::onPackets(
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
    using Clock = std::chrono::steady_clock;
    auto Ns = [](Clock::time_point A, Clock::time_point B) {
      return static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(B - A).count());
    };
    const auto TStart = Clock::now();

    const auto Core = ::CoreApiSnapshot->getTable();
    const auto AmdExt = ::AmdExtSnapshot->getTable();

    const bool ActiveRegion = NumKernelLaunched >= Opts.KernelBeginInterval &&
                              NumKernelLaunched < Opts.KernelEndInterval;

    const auto *OriginalKD =
        reinterpret_cast<const llvm::amdhsa::kernel_descriptor_t *>(
            DispatchPacket->kernel_object);

    if (ActiveRegion) {
      // Instrument and load the kernel on its first dispatch.
      if (!this->isInstrumented(OriginalKD, 0)) {
        const auto TIns = Clock::now();
        std::unique_ptr<llvm::MemoryBuffer> ObjBuf;
        LUTHIER_REPORT_FATAL_ON_ERROR(
            this->runInstrumentationPipelineForDispatch(*OriginalKD)
                .moveInto(ObjBuf));
        LUTHIER_REPORT_FATAL_ON_ERROR(
            this->loadInstrumented(std::move(ObjBuf), OriginalKD, 0)
                .takeError());
        Times.Instrument += Ns(TIns, Clock::now());
        ++Times.NumInstrumented;
      }
      if (!InstrStack) {
        const auto TStk = Clock::now();
        llvm::Error StackErr = llvm::Error::success();
        InstrStack = std::make_unique<luthier::InstrumentationStack>(
            *::CoreApiSnapshot, *::AmdExtSnapshot, StackErr);
        LUTHIER_REPORT_FATAL_ON_ERROR(std::move(StackErr));
        Times.StackSetup += Ns(TStk, Clock::now());
      }
      const auto TLaunch = Clock::now();
      Clock::time_point TSubmitted;
      LUTHIER_REPORT_FATAL_ON_ERROR(this->launchInstrumented(
          *DispatchPacket, Queue, PacketWriter, *InstrStack,
          [&](hsa_signal_t) -> llvm::Error {
            // Called right after the packet is submitted.
            TSubmitted = Clock::now();
            return llvm::Error::success();
          }));
      const auto TDone = Clock::now();
      // Setup before submission vs. submission until launchInstrumented
      // returns (the kernel itself plus the signal/kernarg teardown).
      Times.Launch += Ns(TLaunch, TSubmitted);
      Times.Wait += Ns(TSubmitted, TDone);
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
      const auto TWait = Clock::now();
      PacketWriter(DispatchPacket, 1);
      (void)Core.callFunction<&::CoreApiTable::hsa_signal_wait_scacquire_fn>(
          DispatchPacket->completion_signal, HSA_SIGNAL_CONDITION_LT,
          SignalValue, UINT64_MAX, HSA_WAIT_STATE_ACTIVE);
      Times.Wait += Ns(TWait, Clock::now());
      if (MustDestroySignalAfterLaunch) {
        LUTHIER_REPORT_FATAL_ON_ERROR(LUTHIER_HSA_CALL_ERROR_CHECK(
            Core.callFunction<&::CoreApiTable::hsa_signal_destroy_fn>(
                DispatchPacket->completion_signal),
            "Failed to destroy the dispatch packet's completion signal."));
      }
    }

    Times.Total += Ns(TStart, Clock::now());
    NumKernelLaunched++;
  }
}

//===----------------------------------------------------------------------===//
// rocprofiler-sdk init / fini
//===----------------------------------------------------------------------===//

namespace luthier {

static void printLaunchOnlyTimes(const InstrCountTool &T) {
  auto Ms = [](uint64_t N) { return llvm::formatv("{0:f3} ms", N / 1e6); };
  luthier::errs() << "[InstrCountLaunchOnly] dispatches: "
                  << T.NumKernelLaunched << " (instrumented "
                  << T.Times.NumInstrumented << " kernels)\n"
                  << "[InstrCountLaunchOnly]   instrument+load: "
                  << Ms(T.Times.Instrument) << "\n"
                  << "[InstrCountLaunchOnly]   stack setup:     "
                  << Ms(T.Times.StackSetup) << "\n"
                  << "[InstrCountLaunchOnly]   launch setup:    "
                  << Ms(T.Times.Launch) << "\n"
                  << "[InstrCountLaunchOnly]   submit->done:    "
                  << Ms(T.Times.Wait) << "\n"
                  << "[InstrCountLaunchOnly]   total onPackets: "
                  << Ms(T.Times.Total) << "\n";
}

static void atToolFini(void *) {
  static std::once_flag Once{};
  std::call_once(Once, []() {
    InstrCountTool::withInstance([](InstrCountTool &T) {
      printLaunchOnlyTimes(T);
    });
    InstrCountTool::destroyInstance();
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
  InstrCountTool::withInstance([](InstrCountTool &T) {
    printLaunchOnlyTimes(T);
  });
  llvm::llvm_shutdown();
  luthier::finalizeStreams();
}

static void atToolInit(void *) {
  static std::once_flag Once{};
  std::call_once(Once, [] {
    luthier::initializeStreams();
    luthier::errs() << "Instruction counter (launch-only) tool is launching.\n";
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

    InstrCountTool::createInstance(*RocprofilerLib, *CoreApiSnapshot,
                                   *AmdExtSnapshot, *LoaderSnapshot, Err);
    if (Err)
      llvm::report_fatal_error(std::move(Err));

    const auto Argv = "";
    luthier::registerDebugCLOptions();
    LUTHIER_REPORT_FATAL_ON_ERROR(LUTHIER_GENERIC_ERROR_CHECK(
        llvm::cl::ParseCommandLineOptions(
            1, &Argv, "Luthier ROCm Instruction Counter Tool", &luthier::errs(),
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
  ClientID->name = "Luthier Instruction Counter tool";

  static auto Cfg = rocprofiler_tool_configure_result_t{
      sizeof(rocprofiler_tool_configure_result_t), nullptr,
      &luthier::atToolFini, nullptr};
  return &Cfg;
}
