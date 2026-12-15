//===-- InstrumentationPipelineTrait.h --------------------------*- C++ -*-===//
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
/// CRTP trait for creating and running the instrumentation pipeline used by
/// every HSA tool.
///
/// The trait forwards a set of optional, plugin-style callbacks to
/// the pipeline builder. Each callback is detected on \c Derived via a
/// \c requires-expression; if \c Derived does not define a given method, the
/// corresponding driver callback is a no-op. The detected customization
/// points (all optional) are:
///   - \c createInstrumentationModule(llvm::LLVMContext &)
///   - \c preIROptimizationPasses(llvm::ModulePassManager &)
///   - \c registerInstrumentationAnalyses(llvm::ModuleAnalysisManager &,
///        llvm::MachineFunctionAnalysisManager &)
//===----------------------------------------------------------------------===//
#ifndef LUTHIER_TOOLING_INSTRUMENTATION_PIPELINE_TRAIT_H
#define LUTHIER_TOOLING_INSTRUMENTATION_PIPELINE_TRAIT_H

#include "luthier/Common/ErrorCheck.h"
#include "luthier/HSA/Agent.h"
#include "luthier/HSA/HsaError.h"
#include "luthier/HSA/ISA.h"
#include "luthier/LLVM/streams.h"
#include "luthier/ToolCodeGen/CodeDiscoveryPass.h"
#include "luthier/ToolCodeGen/EntryPoint.h"
#include "luthier/ToolCodeGen/IPPredicatedCFG.h"
#include "luthier/ToolCodeGen/InitialEntryPointAnalysis.h"
#include "luthier/ToolCodeGen/InitialExecutionPointAnalysis.h"
#include "luthier/ToolCodeGen/InstructionTracesAnalysis.h"
#include "luthier/ToolCodeGen/InstrumentationPassBuilder.h"
#include "luthier/ToolCodeGen/IntrinsicProcessorRegistry.h"
#include "luthier/ToolCodeGen/IntrinsicProcessorsAnalysis.h"
#include "luthier/ToolCodeGen/MemoryAllocationAccessor.h"
#include "luthier/ToolCodeGen/ParentPrototypeAnalysis.h"
#include "luthier/ToolCodeGen/PatchPCUsagesPass.h"
#include "luthier/ToolCodeGen/PreviouslyDiscoveredEntryPointsAnalysis.h"
#include "luthier/ToolCodeGen/Prototype.h"
#include "luthier/ToolCodeGen/PrototypeCallGraph.h"
#include "luthier/ToolCodeGen/ToolDeviceCodeParser.h"
#include "luthier/ToolCodeGen/TraceFunctionTranslationAnalysis.h"
#include "luthier/Tooling/HsaMemoryAllocationAccessor.h"
#include "luthier/Tooling/LoadedCodeObjectCache.h"
#include <llvm/CodeGen/MachineModuleInfo.h>
#include <llvm/CodeGen/MachinePassManager.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/PassManager.h>
#include <llvm/MC/TargetRegistry.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Passes/StandardInstrumentations.h>
#include <llvm/Support/AMDHSAKernelDescriptor.h>
#include <llvm/Support/Error.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/SmallVectorMemoryBuffer.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Target/CGPassBuilderOption.h>
#include <llvm/Target/TargetMachine.h>
#include <llvm/TargetParser/AMDGPUTargetParser.h>
#include <algorithm>
#include <memory>
#include <mutex>
#include <string>

namespace luthier {

/// \brief CRTP trait that runs Luthier's per-dispatch instrumentation pipeline.
///
/// \tparam Derived the concrete tool (an \c Tool subclass). It must provide
/// \c buildTargetMachineAndModuleFlagsFromKD, \c parseModule, and be an
/// \c InstrumentationPass for the
/// payload-injection adapter cast to succeed — all of which \c Tool already
/// supplies.
template <typename Derived>
class InstrumentationPipelineTrait {
  /// Intrinsic registry storage
  IntrinsicProcessorRegistry Registry;
  /// HSA API tables
  hsa::ApiTableContainer<::CoreApiTable> CoreTable;
  hsa::ApiTableContainer<::AmdExtTable> AmdExtTable;
  const hsa::ExtensionApiTableInfo<HSA_EXTENSION_AMD_LOADER>::TableType &Loader;

  Derived &derived() { return static_cast<Derived &>(*this); }

  /// Thin Prototype-pass adapter that forwards into the tool's own
  /// \c run(Prototype &, PrototypeAnalysisManager &) so the pipeline can hook
  /// the tool's payload-injection logic in without copying the singleton tool
  /// object.
  ///
  /// Payload creation is a Prototype-level pass now: it reads the target
  /// module's MIR and writes into the instrumentation module, so it needs both
  /// halves of the prototype rather than a single module.
  struct InjectPayloadsAdapter
      : public llvm::RequiredPassInfoMixin<InjectPayloadsAdapter> {
    Derived *T;
    explicit InjectPayloadsAdapter(Derived *T) : T(T) {}
    llvm::PreservedAnalyses run(Prototype &P, PrototypeAnalysisManager &PAM) {
      return T->run(P, PAM);
    }
    static bool isRequired() { return true; }
  };

  /// Host-side resolver for the AMD hostcall FUNCTION_CALL service the
  /// PatchPCUsagesPass runtime resolver falls back to on a wave-side map
  /// miss. Drives Luthier's instrumentation pipeline synchronously against
  /// the callee whose runtime address is \p In[0], loads the resulting
  /// object, publishes the mapping into the on-device resolver table (so
  /// subsequent waves hit the fast path), and hands the instrumented
  /// entry-point address back to the wave in \p Out[0].
  ///
  /// In[] layout (from patchRegMultiFallback):
  ///   In[0] = current callee-reg value (original device-function address)
  ///   In[1] = dispatch packet address
  ///   In[2] = &EntryPointToTraceFunctionAddrMapSegments on the device
  ///   In[3] = &EntryPointToTraceFunctionAddrMapSize on the device
  ///
  /// The table is segmented and append-only (see
  /// \c PatchPCUsagesPass::getMapSegment), and waves scan it without a lock.
  /// The newly-instrumented code object's \c
  /// initEntryPointToTraceFunctionAddrMap ctor appends its own seed entry at
  /// load time — the callback itself never writes the map. Waves that miss on
  /// the same address concurrently each issue a hostcall, so the callback is
  /// serialized and re-checks the table first: only the first miss
  /// instruments and loads the callee; the rest are table hits.
  static void patchPCUsagesHostCallback(std::uint64_t Out[2],
                                        const std::uint64_t In[7]) {
    Out[0] = 0;
    Out[1] = 0;

    const uint64_t CalleeAddr = In[0];
    const uint64_t DispatchPacketAddr = In[1];
    const uint64_t MapSegmentsLocation = In[2];
    const uint64_t MapSizeLocation = In[3];

    // Serialize misses: concurrent hostcalls for the same callee must not
    // instrument and load it twice, and the table's single-writer guarantee
    // relies on device-function loads (whose ctors append) never overlapping.
    static std::mutex CallbackMutex;
    std::lock_guard<std::mutex> CallbackLock(CallbackMutex);

    if (DispatchPacketAddr == 0 || CalleeAddr == 0) {
      luthier::errs() << "[InstrCountTool] patchPCUsagesHostCallback: null "
                         "dispatch packet or callee address; giving up\n";
      return;
    }

    const auto *DispatchPacket =
        reinterpret_cast<const hsa_kernel_dispatch_packet_t *>(
            DispatchPacketAddr);
    // What the wave is actually running: by the time this callback fires,
    // launchInstrumented has already rewritten kernel_object, so the
    // packet names the *instrumented* KD. Normalized to the application's KD
    // below — see getOriginalKernelDescriptor.
    const auto *DispatchedKD =
        reinterpret_cast<const llvm::amdhsa::kernel_descriptor_t *>(
            DispatchPacket->kernel_object);

    Singleton<Derived>::withInstance(
        [&](Derived &T) {

          // The enclosing kernel for everything below has to be the *original*
          // application KD, not the instrumented one the packet points at. The
          // launcher's caches are keyed by the original KD, and
          // CodeDiscoveryPass takes the initial execution point from it — a
          // device function lifted against the instrumented KD would inherit
          // the instrumented kernel's register usage as the application's
          // launch budget (luthier-app-num-vgpr / -sgpr) instead of what the
          // wave really launched with.
          const llvm::amdhsa::kernel_descriptor_t *EnclosingKD =
              T.getOriginalKernelDescriptor(DispatchedKD);
          if (EnclosingKD == nullptr) {
            luthier::errs()
                << "[InstrCountTool] patchPCUsagesHostCallback: dispatched "
                   "kernel_object 0x"
                << llvm::utohexstr(reinterpret_cast<uint64_t>(DispatchedKD))
                << " maps to no cached original kernel descriptor; giving up\n";
            return;
          }

          auto DevRead = [&](uint64_t DevAddr, void *HostBuf, size_t Bytes) {
            return T.getCoreTable().template callFunction<hsa_memory_copy>(
                HostBuf, reinterpret_cast<void *>(DevAddr), Bytes);
          };

          // Read the published entries of the segmented on-device resolver
          // table into \p Entries . Returns \c false on a read failure.
          using EntryT = PatchPCUsagesPass::EntryPointTraceFunctionEntry;
          auto ReadDeviceTable =
              [&](llvm::SmallVectorImpl<EntryT> &Entries) -> bool {
            uint32_t Size = 0;
            if (DevRead(MapSizeLocation, &Size, sizeof(Size)) !=
                HSA_STATUS_SUCCESS) {
              luthier::errs() << "[InstrCountTool] callback: failed to read "
                                 "on-device map size\n";
              return false;
            }
            Entries.resize(Size);
            for (uint32_t I = 0; I < Size;) {
              const unsigned Seg = PatchPCUsagesPass::getMapSegment(I);
              const uint32_t Start = PatchPCUsagesPass::getMapSegmentStart(Seg);
              const uint32_t End = std::min<uint32_t>(
                  Size, Start + PatchPCUsagesPass::getMapSegmentCapacity(Seg));
              uint64_t SegPtr = 0;
              if (DevRead(MapSegmentsLocation + Seg * sizeof(uint64_t), &SegPtr,
                          sizeof(SegPtr)) != HSA_STATUS_SUCCESS ||
                  SegPtr == 0 ||
                  DevRead(SegPtr + (I - Start) * sizeof(EntryT), &Entries[I],
                          (End - I) * sizeof(EntryT)) != HSA_STATUS_SUCCESS) {
                luthier::errs() << "[InstrCountTool] callback: failed to read "
                                   "on-device map segment "
                                << Seg << "\n";
                return false;
              }
              I = End;
            }
            return true;
          };

          // Walk the on-device resolver table for \c TraceAddr == \c CalleeAddr
          // and return the matching \c FnHandleAddr . The runtime table is the
          // single source of truth for the caller/callee mapping. Returns
          // \c true iff we found the entry and wrote its handle into
          // \c Out[0] .
          llvm::SmallVector<EntryT, 32> TableEntries;
          auto TryResolveFromDevice = [&]() -> bool {
            TableEntries.clear();
            if (!ReadDeviceTable(TableEntries))
              return false;
            for (const EntryT &Entry : TableEntries) {
              if (Entry.TraceAddr == CalleeAddr) {
                Out[0] = Entry.FnHandleAddr;
                return true;
              }
            }
            return false;
          };

          // Fast path: an earlier (serialized) callback already brought this
          // callee up — concurrent waves that missed on the same address each
          // issue a hostcall — so its entry is already in the table.
          if (TryResolveFromDevice()) {
            luthier::errs() << "[InstrCountTool] callback: table hit for 0x"
                            << llvm::utohexstr(CalleeAddr) << " -> 0x"
                            << llvm::utohexstr(Out[0]) << "\n";
            return;
          }

          // \c TableEntries holds the table as of the re-check above.
          llvm::ArrayRef<EntryT> PreviouslyDiscovered(TableEntries);

          // Run the instrumentation pipeline over the device function starting
          // at CalleeAddr. Same TargetMachine / segment context as the
          // dispatch's enclosing kernel.
          std::unique_ptr<llvm::MemoryBuffer> ObjBuf;
          if (auto E = T.runInstrumentationPipelineForDeviceFunction(
                            *EnclosingKD, CalleeAddr, PreviouslyDiscovered)
                           .moveInto(ObjBuf)) {
            luthier::errs()
                << "[InstrCountTool] callback: pipeline failed for 0x"
                << llvm::utohexstr(CalleeAddr) << ": "
                << llvm::toString(std::move(E)) << "\n";
            return;
          }

          // Dump the pipeline output for offline inspection.
          {
            static std::atomic<unsigned> Seq{0};
            unsigned Idx = Seq.fetch_add(1);
            std::string Path =
                (llvm::Twine("/tmp/luthier-devfn-") + llvm::Twine(Idx) + ".o")
                    .str();
            std::error_code EC;
            llvm::raw_fd_ostream OS(Path, EC);
            if (!EC) {
              OS.write(ObjBuf->getBufferStart(), ObjBuf->getBufferSize());
              luthier::errs()
                  << "[InstrCountTool] callback: dumped devfn "
                  << ObjBuf->getBufferSize() << " bytes to " << Path << "\n";
            }
          }

          // Load the object linked against the enclosing kernel's
          // already-loaded Luthier globals. The load fires the new code
          // object's
          // \c initEntryPointToTraceFunctionAddrMap ctor, which appends its
          // (CalleeAddr → \c FnHandleAddr ) seed entry to the existing runtime
          // table — that publish is the entire point of loading here; the
          // loader itself no longer hands back an entry-point address. This
          // callback is serialized, so the ctor is the table's only writer.
          if (auto E = T.loadInstrumentedDeviceFunction(std::move(ObjBuf),
                                                        EnclosingKD, 0)) {
            luthier::errs() << "[InstrCountTool] callback: load failed for 0x"
                            << llvm::utohexstr(CalleeAddr) << ": "
                            << llvm::toString(std::move(E)) << "\n";
            return;
          }

          // The device table now carries the ctor-installed mapping. Read it
          // back and do the lookup fresh.
          // A miss here is a codegen bug, not a transient condition: the
          // object loaded fine but carries no ctor seeding this callee, so
          // every later miss on it would re-instrument and re-load it, and
          // the wave would branch to the 0 handle in the meantime. Fail
          // loudly instead.
          if (!TryResolveFromDevice()) {
            llvm::report_fatal_error(
                llvm::Twine("[InstrCountTool] callback: no map entry for 0x") +
                    llvm::utohexstr(CalleeAddr) +
                    " after load; the new code object's ctor did not seed "
                    "one",
                /*gen_crash_diag=*/false);
          }
          luthier::errs() << "[InstrCountTool] callback: mapped 0x"
                          << llvm::utohexstr(CalleeAddr) << " -> 0x"
                          << llvm::utohexstr(Out[0]) << "\n";
        });
  }

public:
  InstrumentationPipelineTrait(
      hsa::ApiTableContainer<::CoreApiTable> CoreTable,
      hsa::ApiTableContainer<::AmdExtTable> AmdExtTable,
      const hsa::ExtensionApiTableInfo<HSA_EXTENSION_AMD_LOADER>::TableType
          &Loader)
      : CoreTable(CoreTable), AmdExtTable(AmdExtTable), Loader(Loader) {};

  IntrinsicProcessorRegistry &getIntrinsicProcessorRegistry() {
    return Registry;
  }

  const IntrinsicProcessorRegistry &getIntrinsicProcessorRegistry() const {
    return Registry;
  }

  /// The target machine of a kernel's agent, along with the xnack and sramecc
  /// target ID settings of its ISA, which LLVM takes as module flags rather
  /// than subtarget features
  struct TargetMachineAndModuleFlags {
    std::unique_ptr<llvm::TargetMachine> TM;
    llvm::AMDGPU::TargetIDSetting Xnack;
    llvm::AMDGPU::TargetIDSetting SramEcc;
  };

  /// \param KD A kernel descriptor residing on device memory
  /// \returns The \c llvm::TargetMachine associated with the \c hsa_agent_t
  /// that owns the \p KD, along with the xnack and sramecc target ID settings
  /// of its ISA on success, \c llvm::Error on failure.
  llvm::Expected<TargetMachineAndModuleFlags>
  buildTargetMachineAndModuleFlagsFromKD(
      const llvm::amdhsa::kernel_descriptor_t *KD) {
    hsa_amd_pointer_info_t PointerInfo{};
    PointerInfo.size = sizeof(hsa_amd_pointer_info_t);
    LUTHIER_RETURN_ON_ERROR(LUTHIER_HSA_CALL_ERROR_CHECK(
        AmdExtTable.template callFunction<hsa_amd_pointer_info>(
            const_cast<void *>(reinterpret_cast<const void *>(KD)),
            &PointerInfo, nullptr, nullptr, nullptr),
        "Failed to query HSA pointer info for kernel descriptor."));
    hsa_agent_t Agent = PointerInfo.agentOwner;

    llvm::SmallVector<hsa_isa_t, 1> Isas;
    LUTHIER_RETURN_ON_ERROR(
        hsa::agentGetSupportedISAs(CoreTable, Agent, Isas));
    LUTHIER_RETURN_ON_ERROR(LUTHIER_GENERIC_ERROR_CHECK(
        !Isas.empty(), "Agent reports no supported ISAs."));
    hsa_isa_t Isa = Isas.front();

    auto TripleOrErr = hsa::isaGetTargetTriple(CoreTable, Isa);
    LUTHIER_RETURN_ON_ERROR(TripleOrErr.takeError());
    auto CPUOrErr = hsa::isaGetGPUName(CoreTable, Isa);
    LUTHIER_RETURN_ON_ERROR(CPUOrErr.takeError());
    auto XnackOrErr = hsa::isaGetXnackSupport(CoreTable, Isa);
    LUTHIER_RETURN_ON_ERROR(XnackOrErr.takeError());
    auto SramEccOrErr = hsa::isaGetSramEcc(CoreTable, Isa);
    LUTHIER_RETURN_ON_ERROR(SramEccOrErr.takeError());
    /// xnack and sramecc are conveyed via module flags; the feature string only
    /// carries the per-kernel features below
    llvm::SubtargetFeatures Features;

    // Fold the per-kernel wavefront size and CU/WGP execution mode out of the
    // kernel descriptor into the subtarget feature string. Both features only
    // exist on gfx10+; pre-gfx10 hardware is always wave64 and CU mode and has
    // no \c wavefrontsize32 / \c cumode subtarget features to set.
    if (llvm::AMDGPU::getIsaVersion(*CPUOrErr).Major >= 10) {
      const bool IsWave32 = AMDHSA_BITS_GET(
          KD->kernel_code_properties,
          llvm::amdhsa::KERNEL_CODE_PROPERTY_ENABLE_WAVEFRONT_SIZE32);
      Features.AddFeature(IsWave32 ? "wavefrontsize32" : "wavefrontsize64");
      // WGP_MODE set => the kernel runs in WGP mode (cumode disabled); clear
      // => CU mode (cumode enabled).
      const bool IsWGPMode =
          AMDHSA_BITS_GET(KD->compute_pgm_rsrc1,
                          llvm::amdhsa::COMPUTE_PGM_RSRC1_GFX10_PLUS_WGP_MODE);
      Features.AddFeature("cumode", /*Enable=*/!IsWGPMode);
      // TODO: add missing tgsplit feature
    }

    std::string ErrMsg;
    const llvm::Target *TheTarget =
        llvm::TargetRegistry::lookupTarget(*TripleOrErr, ErrMsg);
    LUTHIER_RETURN_ON_ERROR(LUTHIER_GENERIC_ERROR_CHECK(
        TheTarget != nullptr,
        llvm::formatv("TargetRegistry::lookupTarget failed for triple {0}: {1}",
                      TripleOrErr->str(), ErrMsg)));

    llvm::TargetOptions TMOpts;
    // Force this to on to support ctor/dtor kernels
    TMOpts.UseInitArray = true;
    std::unique_ptr<llvm::TargetMachine> TM(TheTarget->createTargetMachine(
        *TripleOrErr, *CPUOrErr, Features.getString(), TMOpts,
        /*RM=*/std::nullopt));
    LUTHIER_RETURN_ON_ERROR(LUTHIER_GENERIC_ERROR_CHECK(
        TM != nullptr, "createTargetMachine returned nullptr."));
    TM->setOptLevel(llvm::CodeGenOptLevel::Default);
    return TargetMachineAndModuleFlags{std::move(TM), *XnackOrErr,
                                       *SramEccOrErr};
  }

  /// Register the common set of instrumentation analyses on \p MAM / \p MFAM
  /// for the kernel described by \p KD. \p MMI and \p MDParser must outlive the
  /// pass run that consumes them. After the common analyses are registered, the
  /// tool's optional \c registerInstrumentationAnalyses(MAM, MFAM) hook (if
  /// present) is invoked so a tool can add its own.
  void
  registerInstrumentationAnalyses(llvm::MachineModuleInfo &MMI,
                                  llvm::ModuleAnalysisManager &MAM,
                                  llvm::MachineFunctionAnalysisManager &MFAM) {
    Derived &D = derived();

    MAM.registerPass([&] { return llvm::MachineModuleAnalysis(MMI); });
    MFAM.registerPass([] { return luthier::InstructionTracesAnalysis(); });
    MFAM.registerPass(
        [] { return luthier::TraceFunctionTranslationAnalysis(); });
    MAM.registerPass([] { return luthier::InitialEntryPointAnalysis(); });
    MAM.registerPass([] { return luthier::InitialExecutionPointAnalysis(); });
    MAM.registerPass([&] {
      return luthier::MemoryAllocationAnalysis(
          std::make_unique<luthier::HsaMemoryAllocationAccessor>(
              static_cast<const LoadedCodeObjectCache &>(D), CoreTable,
              AmdExtTable, Loader));
    });

    if constexpr (requires(Derived &Tool) {
                    Tool.registerInstrumentationAnalyses(MAM, MFAM);
                  })
      D.registerInstrumentationAnalyses(MAM, MFAM);
  }

  /// Assemble and run the standard instrumentation pipeline for the kernel
  /// referenced by \p KD, returning the resulting relocatable object-file
  /// bytes.
  ///
  /// The pipeline itself comes from
  /// \c InstrumentationPassBuilder::buildInstrumentationPipeline: code
  /// discovery, the tool's payload injection, IModule optimization and
  /// intrinsic lowering, AMDGPU codegen, and finally the target-module patch
  /// plus asm printing. \p Level selects the optimization level used for the
  /// instrumentation module's IR pipeline.
  llvm::Expected<std::unique_ptr<llvm::MemoryBuffer>>
  runInstrumentationPipelineForDispatch(
      const llvm::amdhsa::kernel_descriptor_t &KD,
      llvm::OptimizationLevel Level = llvm::OptimizationLevel::O3) {
    return runInstrumentationPipelineImpl(KD, luthier::EntryPoint(KD), {},
                                          Level);
  }

  /// Assemble and run the instrumentation pipeline for a device function
  /// reached at runtime by \p EnclosingKD 's dispatch, seeded to start
  /// discovery at \p DevFuncAddr rather than a kernel entry.
  ///
  /// Used from \c PatchPCUsagesPass 's host callback when a wave hits an
  /// indirect callee whose runtime address is not yet in the on-device
  /// resolver table — the callback synchronously lifts + instruments the
  /// callee, loads the resulting code object, and publishes the mapping.
  ///
  /// The execution point stays as \p EnclosingKD because segment allocation
  /// lookups and target-machine features are all keyed off the kernel this
  /// device function is being called from; the code-discovery seed however
  /// is the raw device address.
  llvm::Expected<std::unique_ptr<llvm::MemoryBuffer>>
  runInstrumentationPipelineForDeviceFunction(
      const llvm::amdhsa::kernel_descriptor_t &EnclosingKD,
      uint64_t DevFuncAddr,
      llvm::ArrayRef<PatchPCUsagesPass::EntryPointTraceFunctionEntry>
          PreviouslyDiscovered = {},
      llvm::OptimizationLevel Level = llvm::OptimizationLevel::O3) {
    return runInstrumentationPipelineImpl(EnclosingKD,
                                          luthier::EntryPoint(DevFuncAddr),
                                          PreviouslyDiscovered, Level);
  }

private:
  /// Shared body for the kernel and device-function pipeline entries. \p
  /// TargetMachineKD is the KD whose subtarget features and agent context
  /// the pipeline lowers against (always the kernel being dispatched, even
  /// for a mid-dispatch device-function bring-up). \p InitialEP is the
  /// entry point \c CodeDiscoveryPass will walk from — a kernel descriptor
  /// for a kernel launch, a raw device address for an indirect callee.
  /// \p Level is the IR optimization level.
  llvm::Expected<std::unique_ptr<llvm::MemoryBuffer>>
  runInstrumentationPipelineImpl(
      const llvm::amdhsa::kernel_descriptor_t &TargetMachineKD,
      const luthier::EntryPoint &InitialEP,
      llvm::ArrayRef<PatchPCUsagesPass::EntryPointTraceFunctionEntry>
          PreviouslyDiscovered,
      llvm::OptimizationLevel Level) {
    Derived &D = derived();

    auto TMAndFlagsOrErr =
        buildTargetMachineAndModuleFlagsFromKD(&TargetMachineKD);
    LUTHIER_RETURN_ON_ERROR(TMAndFlagsOrErr.takeError());
    std::unique_ptr<llvm::TargetMachine> TM = std::move(TMAndFlagsOrErr->TM);
    const llvm::AMDGPU::TargetIDSetting Xnack = TMAndFlagsOrErr->Xnack;
    const llvm::AMDGPU::TargetIDSetting SramEcc = TMAndFlagsOrErr->SramEcc;

    llvm::LLVMContext Ctx;
    auto TargetM = std::make_unique<llvm::Module>("luthier.target", Ctx);
    TargetM->setTargetTriple(TM->getTargetTriple());
    TargetM->setDataLayout(TM->createDataLayout());

    using llvm::AMDGPU::TargetIDSetting;
    for (auto [Name, Setting] : {std::pair{"amdgpu.xnack", Xnack},
                                 std::pair{"amdgpu.sramecc", SramEcc}}) {
      if (Setting == TargetIDSetting::On || Setting == TargetIDSetting::Off)
        TargetM->addModuleFlag(
            llvm::Module::Error, Name,
            static_cast<uint32_t>(Setting == TargetIDSetting::On));
    }

    // The prototype owns both modules for the whole run. The instrumentation
    // module holds the tool's hooks: either the tool builds it, or its embedded
    // device-side bitcode is parsed here. It is populated up front rather than
    // materialized mid-pipeline, because every pass from payload injection
    // onwards expects both halves of the prototype to exist.
    llvm::Triple ToolTriple = TM->getTargetTriple();
    std::string ToolCPU(TM->getTargetCPU());
    llvm::SubtargetFeatures ToolFeatures(TM->getTargetFeatureString());

    std::unique_ptr<llvm::Module> IModuleM;
    if constexpr (requires(Derived &Tool) {
                    Tool.createInstrumentationModule(Ctx);
                  }) {
      IModuleM = D.createInstrumentationModule(Ctx);
    } else {
      LUTHIER_RETURN_ON_ERROR(
          D.parseModule(ToolTriple, ToolCPU, ToolFeatures, Xnack, SramEcc, Ctx)
              .moveInto(IModuleM));
    }
    IModuleM->setTargetTriple(ToolTriple);
    IModuleM->setDataLayout(TM->createDataLayout());

    // Record the dispatch's entry/execution point on the target module so the
    // corresponding analyses can read them without knowing where a kernel
    // descriptor comes from. Entry point can be a kernel or a raw device
    // address (device-function bring-up path); execution point is always
    // the enclosing kernel, since segment/agent context is that kernel's.
    luthier::setInitialEntryPoint(*TargetM, InitialEP);
    luthier::setInitialExecutionPoint(*TargetM, TargetMachineKD);

    luthier::Prototype IP(std::move(TargetM), std::move(IModuleM));

    llvm::MachineModuleInfo MMI(TM.get());

    llvm::SmallVector<char, 0> ObjBuf;
    llvm::raw_svector_ostream ObjOS(ObjBuf);

    // Each of the prototype's two modules gets its own set of managers. They
    // must not be shared: LLVM reaches a module's inner managers through
    // proxies whose invalidation hook clears the inner manager wholesale
    // (FunctionAnalysisManagerModuleProxy::Result::invalidate in
    // PassManager.cpp), and a nested llvm::ModulePassManager re-invalidates
    // after every pass it runs. With one shared set, the first pass of the
    // instrumentation module's IR pipeline to report PreservedAnalyses::none()
    // therefore destroys the target module's cached MachineFunctionAnalysis
    // results -- and with them the lifted target MIR those results own.
    //
    // Declaration order matters: these are destroyed in reverse, and an inner
    // analysis-manager proxy's destructor clears the manager it proxies. So an
    // outer manager must be declared after everything it proxies -- innermost
    // first, the Prototype manager (which proxies all six) last.
    llvm::LoopAnalysisManager TargetLAM, ILAM;
    llvm::FunctionAnalysisManager TargetFAM, IFAM;
    llvm::CGSCCAnalysisManager TargetCGAM, ICGAM;
    llvm::MachineFunctionAnalysisManager TargetMFAM, IMFAM;
    llvm::ModuleAnalysisManager TargetMAM, IMAM;
    luthier::PrototypeAnalysisManager IPAM;

    const luthier::InstrumentationPassBuilder::ModuleAnalysisManagers TargetAMs{
        TargetMAM, TargetCGAM, TargetFAM, TargetLAM, TargetMFAM};
    const luthier::InstrumentationPassBuilder::ModuleAnalysisManagers IAMs{
        IMAM, ICGAM, IFAM, ILAM, IMFAM};

    // PIC + SI must outlive the pipeline run. StandardInstrumentations reads
    // --print-after-all / --print-before-all / --print-changed / -time-passes
    // and registers the corresponding PassInstrumentationCallbacks.
    llvm::PassInstrumentationCallbacks PIC;
    llvm::StandardInstrumentations SI(Ctx, /*DebugLogging=*/false);

    luthier::InstrumentationPassBuilder PB(*TM, llvm::PipelineTuningOptions(),
                                           std::nullopt, &PIC);
    PB.registerPrototypeAnalyses(IPAM);
    PB.registerAnalyses(TargetAMs);
    PB.registerAnalyses(IAMs);
    PB.crossRegisterProxies(IPAM, TargetAMs, IAMs);

    // StandardInstrumentations takes a single ModuleAnalysisManager, used only
    // by its optional debug instrumentation (-print-changed, CFG checking).
    // The instrumentation module is where all the heavy pipelines run, so it is
    // the one worth wiring up.
    SI.registerCallbacks(PIC, &IMAM);

    // Both modules need the common analyses: a module analysis is resolved out
    // of the manager belonging to the module it is asked about. The single MMI
    // is deliberately shared -- it owns the MCContext the MachineFunctions of
    // both modules are created against, and TargetModulePatcherPass moves MIR
    // between them.
    registerInstrumentationAnalyses(MMI, TargetMAM, TargetMFAM);
    registerInstrumentationAnalyses(MMI, IMAM, IMFAM);

    llvm::SmallVector<PreviouslyDiscoveredEntryPointsAnalysis::EntryType>
        PrevDiscoveredVec(PreviouslyDiscovered.begin(),
                          PreviouslyDiscovered.end());
    TargetMAM.registerPass(
        [PD = std::move(PrevDiscoveredVec)]() mutable {
          return PreviouslyDiscoveredEntryPointsAnalysis(
              llvm::ArrayRef<PreviouslyDiscoveredEntryPointsAnalysis::EntryType>(
                  PD));
        });

    // Intrinsic lowering resolves each luthier:: intrinsic through this
    // registry, which the tool owns.
    for (llvm::ModuleAnalysisManager *M : {&TargetMAM, &IMAM})
      M->registerPass([this] {
        return luthier::IntrinsicsProcessorsAnalysis(
            getIntrinsicProcessorRegistry());
      });

    // The machine-function passes InjectedPayloadPEIPass and SVAPhysVGPRPinPass
    // resolve their module back to the owning prototype through this map, and
    // read the analysis with getCachedResult -- so it has to be registered and
    // materialized before the pipeline runs.
    luthier::ModuleToPrototypeMap ParentMap;
    ParentMap.registerPrototype(IP);
    for (llvm::ModuleAnalysisManager *M : {&TargetMAM, &IMAM})
      M->registerPass(
          [&ParentMap] { return luthier::ParentPrototypeAnalysis(ParentMap); });

    llvm::CGPassBuilderOption CGPBO = llvm::getCGPassBuilderOption(*TM);

    luthier::PrototypePassManager IPPM;
    LUTHIER_RETURN_ON_ERROR(PB.buildInstrumentationPipeline(
        IPPM, TargetMAM,
        // The instrumentation stage: the tool's own payload injection, then any
        // extra IR-level passes it asks for.
        [&D](luthier::PrototypePassManager &PPM, llvm::OptimizationLevel) {
          PPM.addPass(InjectPayloadsAdapter(&D));
          if constexpr (requires(Derived &Tool) {
                          Tool.preIROptimizationPasses(PPM);
                        })
            D.preIROptimizationPasses(PPM);
        },
        patchPCUsagesHostCallback, Level, llvm::CodeGenFileType::ObjectFile,
        CGPBO, &ObjOS, MMI.getContext(), &PIC));

    // ParentPrototypeAnalysis is consumed via getCachedResult, so materialize
    // it for both modules up front, each in its own manager.
    (void)IMAM.getResult<luthier::ParentPrototypeAnalysis>(
        IP.getInstrumentationModule());
    (void)TargetMAM.getResult<luthier::ParentPrototypeAnalysis>(
        IP.getTargetModule());

    IPPM.run(IP, IPAM);

    return std::make_unique<llvm::SmallVectorMemoryBuffer>(
        std::move(ObjBuf), "luthier.instrumented",
        /*RequiresNullTerminator=*/false);
  }
};

} // namespace luthier

#endif // LUTHIER_TOOLING_INSTRUMENTATION_PIPELINE_TRAIT_H
