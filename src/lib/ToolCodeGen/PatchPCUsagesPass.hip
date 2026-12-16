//===-- PatchPCUsagesPass.hip --------------------------------*- C++ -*-===//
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
/// Implements both the host and device-side logic of
/// \c luthier::PatchPCUsagesPass.
//===----------------------------------------------------------------------===//
#include "luthier/ToolCodeGen/PatchPCUsagesPass.h"
#include "luthier/ToolCodeGen/ToolDeviceCodeOffloadParser.h"
#include "luthier/Intrinsic/Intrinsics.h"
#include <cstdint>
#include <hip/hip_runtime.h>

#ifndef __HIP_DEVICE_COMPILE__
#include "luthier/Common/ErrorCheck.h"
#include "luthier/Common/GenericLuthierError.h"
#include "luthier/ToolCodeGen/EntryPoint.h"
#include "luthier/ToolCodeGen/FunctionAnnotations.h"
#include "luthier/ToolCodeGen/IPPredicatedCFG.h"
#include "luthier/ToolCodeGen/IPPredicatedLivenessPass.h"
#include "luthier/ToolCodeGen/InitialEntryPointAnalysis.h"
#include "luthier/ToolCodeGen/InjectedPayloadAndInstPointAnalysis.h"
#include "luthier/ToolCodeGen/PredicatedMachineBasicBlock.h"
#include "luthier/ToolCodeGen/PrototypeCallGraph.h"
#include "luthier/ToolCodeGen/TargetMachineInstrMDNode.h"
#include "luthier/ToolCodeGen/RegValueMetadata.h"
#include "luthier/ToolCodeGen/TraceFunctionTranslator.h"
#include <SIInstrInfo.h>
#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/MapVector.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SetVector.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/CodeGen/LivePhysRegs.h>
#include <llvm/CodeGen/MachineBasicBlock.h>
#include <llvm/CodeGen/MachineFunction.h>
#include <llvm/CodeGen/MachineFunctionAnalysis.h>
#include <llvm/CodeGen/MachineInstr.h>
#include <llvm/CodeGen/MachineInstrBuilder.h>
#include <llvm/CodeGen/MachineRegisterInfo.h>
#include <llvm/CodeGen/TargetInstrInfo.h>
#include <llvm/CodeGen/TargetSubtargetInfo.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/GlobalVariable.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/InstIterator.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/IntrinsicsAMDGPU.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Module.h>
#include <llvm/MC/MCRegister.h>
#include <llvm/Support/Debug.h>
#include <llvm/Support/ErrorHandling.h>
#include <llvm/Support/FormatVariadic.h>
#include <llvm/CodeGen/MachineModuleInfo.h>
#include <llvm/Linker/Linker.h>
#include <llvm/Transforms/Utils/Cloning.h>
#include <llvm/Target/TargetMachine.h>
#include <llvm/TargetParser/SubtargetFeature.h>
#include <llvm/Transforms/Utils/BasicBlockUtils.h>
#include <llvm/Transforms/Utils/Local.h>
#include <llvm/Transforms/Utils/ModuleUtils.h>
#endif // __HIP_DEVICE_COMPILE__

#undef DEBUG_TYPE
#define DEBUG_TYPE "luthier-patch-pc-usages"


//===----------------------------------------------------------------------===//
// Device side
//===----------------------------------------------------------------------===//


using LuthierPCUEntry = luthier::PatchPCUsagesPass::EntryPointTraceFunctionEntry;
using LuthierPCUPass = luthier::PatchPCUsagesPass;

/// The runtime resolver table lives entirely in device memory: plain
/// \c __device__ globals (zero-initialized by the loader) plus segments and a
/// hash index allocated from the device heap. The table is written only by
/// the device-side ctor of a loaded code object and read by waves, so nothing
/// needs host-coherent memory. The host reads it back through
/// \c hsa_memory_copy using the addresses waves pass in the miss hostcall
/// (see \c InstrumentationPipelineTrait::patchPCUsagesHostCallback), and a
/// device-function code object binds these globals to the enclosing kernel's
/// definitions at load time.
///
/// Segments of the runtime resolver table's log. See \c PatchPCUsagesPass::getMapSegment for the layout. Segments
/// are allocated on demand by the (single) writer and never moved or freed
/// while the table is live, which is what lets readers walk it without a
/// lock.
__attribute__((device)) LuthierPCUEntry
    *EntryPointToTraceFunctionAddrMapSegments[LuthierPCUPass::MapNumSegments];

/// Number of published entries. The writer release-stores it after the
/// entries it covers; readers acquire-load it and only look below it.
__attribute__((device))
std::uint32_t EntryPointToTraceFunctionAddrMapSize;

/// Number of entries the enclosing kernel's own ctor published before the
/// kernel was first dispatched. Their code is resident before any wave
/// starts, so a hit on them needs no instruction-cache invalidation; every
/// later entry belongs to a code object loaded while waves may be running.
__attribute__((device))
std::uint32_t EntryPointToTraceFunctionAddrMapStaticSize;

/// Non-zero once the enclosing kernel's ctor has initialized the table.
__attribute__((device))
std::uint32_t EntryPointToTraceFunctionAddrMapInitialized;

/// Open-addressing hash index (\c PatchPCUsagesPass::MapHashCapacity slots)
/// over the table, allocated zeroed by the enclosing kernel's ctor. See
/// \c PatchPCUsagesPass::getMapHashSlot.
__attribute__((device)) LuthierPCUEntry *EntryPointToTraceFunctionAddrMapHash;

//===----------------------------------------------------------------------===//
// TEMPORARY profiling regions (SQ perf counters gated by MODE.DISABLE_PERF)
//===----------------------------------------------------------------------===//

/// Bit mask selecting which regions of the PC-patching hooks run with
/// SQ performance counting enabled (MODE.DISABLE_PERF = 0). The host side of
/// The mask is a compile-time constant, so every test below folds away.
/// The tool is expected to set MODE.DISABLE_PERF = 1 at kernel start.
enum LuthierPCUProfRegion : unsigned {
  PCUProfHookMulti = 1u << 0,   ///< whole patchRegMulti body
  PCUProfWalk = 1u << 2,        ///< lock-free table walk
  PCUProfICacheInv = 1u << 3,   ///< the s_icache_inv itself
  PCUProfHookSingle = 1u << 4,  ///< whole patchRegSingle body
  PCUProfMiss = 1u << 5,        ///< hostcall miss path
  PCUProfSkipICacheInv = 1u << 6, ///< not a region: drop s_icache_inv (A/B)
  PCUProfStatic = 1u << 7,      ///< compile-time candidate compares
  PCUProfReadReg = 1u << 8,     ///< readReg of the app's jump target
  PCUProfWriteRes = 1u << 9,    ///< readfirstlane + writeReg of a hit
  PCUProfOutsideHook = 1u << 10, ///< inverted: counting OFF inside the hooks
  PCUProfForceMiss = 1u << 11,  ///< not a region: skip the hash (test host reads)
};

/// TEMPORARY: hard-coded profiling region mask (edit + rebuild to change).
#ifndef LuthierPCUProfMask
#define LuthierPCUProfMask 0u
#endif

/// hwreg(HW_REG_MODE, 26, 1): MODE.DISABLE_PERF on GFX9.
#define LUTHIER_HWREG_MODE_DISABLE_PERF (1 | (26 << 6) | (0 << 11))

#define LUTHIER_PCU_PROF_BEGIN(Bit)                                            \
  do {                                                                         \
    if (LuthierPCUProfMask & (Bit))                                            \
      __builtin_amdgcn_s_setreg(LUTHIER_HWREG_MODE_DISABLE_PERF, 0);           \
  } while (0)

#define LUTHIER_PCU_PROF_END(Bit)                                              \
  do {                                                                         \
    if (LuthierPCUProfMask & (Bit))                                            \
      __builtin_amdgcn_s_setreg(LUTHIER_HWREG_MODE_DISABLE_PERF, 1);           \
  } while (0)

/// Inverted region: counting is turned OFF inside it (use with counting left on
/// at kernel start to measure everything except the hook bodies).
#define LUTHIER_PCU_PROF_BEGIN_INV(Bit)                                        \
  do {                                                                         \
    if (LuthierPCUProfMask & (Bit))                                            \
      __builtin_amdgcn_s_setreg(LUTHIER_HWREG_MODE_DISABLE_PERF, 1);           \
  } while (0)

#define LUTHIER_PCU_PROF_END_INV(Bit)                                          \
  do {                                                                         \
    if (LuthierPCUProfMask & (Bit))                                            \
      __builtin_amdgcn_s_setreg(LUTHIER_HWREG_MODE_DISABLE_PERF, 0);           \
  } while (0)

#define LUTHIER_PCU_ICACHE_INV()                                               \
  do {                                                                         \
    if (!(LuthierPCUProfMask & PCUProfSkipICacheInv)) {                        \
      LUTHIER_PCU_PROF_BEGIN(PCUProfICacheInv);                                \
      luthier::sICacheInv();                                                   \
      LUTHIER_PCU_PROF_END(PCUProfICacheInv);                                  \
    }                                                                          \
  } while (0)


/// A set of statically-known \c EntryPointTraceFunctionEntry table +
/// entry count. Used to initialize the \c EntryPointToTraceFunctionAddrMap
/// value at load time. Only emitted when the initial entry point is a
/// kernel.
__attribute__((device, constant))
const luthier::PatchPCUsagesPass::EntryPointTraceFunctionEntry *
    EntryPointToTraceFunctionAddrMapSeed{nullptr};

__attribute__((device, constant))
std::uint32_t
    EntryPointToTraceFunctionAddrMapSeedSize =
        0;

namespace {


/// Writes a single, statically-known target address into
/// \p Reg. Emitted at every site with only a single possible target.
static __attribute__((device)) void
patchRegSingle(llvm::MCRegister Reg, std::uint64_t FnHandleAddr);
  
/// Variadic-template multi-target hook. Every pack element is a
/// \c EntryPointTraceFunctionEntry enumerating one candidate branch target
/// known statically. At runtime the hook reads the app's jump target from
/// \p SrcReg, checks each compile-time pair, writes the matching
/// \c FnHandleAddr into \p DstReg on hit, or drops through to the
/// \c EntryPointToTraceFunctionAddrMap + hostcall fallback when nothing
/// matches. \p SrcReg is never written: it is the app's register and may stay
/// live past the jump (e.g. a callee address reused by a later call), so it
/// must keep holding the app-domain address.
template <typename... Pairs>
static __attribute__((device)) void
patchRegMulti(llvm::MCRegister SrcReg, llvm::MCRegister DstReg,
              std::uint64_t HostFnPtr, Pairs... Ps);


/// ctor used to dynamically allocate the
/// \c EntryPointToTraceFunctionAddrMap
__attribute__((device, used, constructor)) static void
initEntryPointToTraceFunctionAddrMap();

/// dtor used to release the table \c initEntryPointToTraceFunctionAddrMap
/// allocated.
__attribute__((device, destructor)) static void
finiEntryPointToTraceFunctionAddrMap();



/// Append \p N entries to the runtime table and publish them. Must only be
/// called by the table's single writer (see \c PatchPCUsagesPass).
/// Insert \p E into the hash index; \p Dynamic sets
/// \c PatchPCUsagesPass::MapHashDynamicBit on the stored handle. The value is
/// stored before the key, and both are published by the caller's release
/// store of the table size. A full index silently drops the entry: it stays
/// in the log and the host serves it.
__attribute__((device)) static void
insertIntoEntryPointToTraceFunctionAddrMapHash(const LuthierPCUEntry &E,
                                               bool Dynamic) {
  LuthierPCUEntry *H = __scoped_atomic_load_n(
      &EntryPointToTraceFunctionAddrMapHash, __ATOMIC_RELAXED,
      __MEMORY_SCOPE_DEVICE);
  if (H == nullptr || E.TraceAddr == 0)
    return;
  const std::uint32_t Mask = LuthierPCUPass::MapHashCapacity - 1u;
  std::uint32_t Slot = LuthierPCUPass::getMapHashSlot(E.TraceAddr);
  for (std::uint32_t Probe = 0; Probe < LuthierPCUPass::MapHashCapacity;
       ++Probe, Slot = (Slot + 1u) & Mask) {
    const std::uint64_t Key = __scoped_atomic_load_n(
        &H[Slot].TraceAddr, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    if (Key == E.TraceAddr)
      return; // already indexed
    if (Key != 0)
      continue;
    __scoped_atomic_store_n(
        &H[Slot].FnHandleAddr,
        E.FnHandleAddr | (Dynamic ? LuthierPCUPass::MapHashDynamicBit : 0),
        __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    __scoped_atomic_store_n(&H[Slot].TraceAddr, E.TraceAddr, __ATOMIC_RELAXED,
                            __MEMORY_SCOPE_DEVICE);
    return;
  }
}

__attribute__((device)) static void
appendToEntryPointToTraceFunctionAddrMap(const LuthierPCUEntry *Src,
                                         std::uint32_t N, bool Dynamic) {
  const std::uint32_t Old = __scoped_atomic_load_n(
      &EntryPointToTraceFunctionAddrMapSize, __ATOMIC_RELAXED,
      __MEMORY_SCOPE_DEVICE);
  for (std::uint32_t I = 0; I < N; ++I) {
    const std::uint32_t Idx = Old + I;
    const unsigned Seg = LuthierPCUPass::getMapSegment(Idx);
    LuthierPCUEntry *S = __scoped_atomic_load_n(
        &EntryPointToTraceFunctionAddrMapSegments[Seg], __ATOMIC_RELAXED,
        __MEMORY_SCOPE_DEVICE);
    if (S == nullptr) {
      S = static_cast<LuthierPCUEntry *>(malloc(
          sizeof(LuthierPCUEntry) * LuthierPCUPass::getMapSegmentCapacity(Seg)));
      // Published to readers by the release store of the count below.
      __scoped_atomic_store_n(&EntryPointToTraceFunctionAddrMapSegments[Seg], S,
                              __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    S[Idx - LuthierPCUPass::getMapSegmentStart(Seg)] = Src[I];
    insertIntoEntryPointToTraceFunctionAddrMapHash(Src[I], Dynamic);
  }
  // Release-store the count at agent scope: it publishes the entries (and any
  // new segment pointer) written above to waves of other dispatches that are
  // already running and scanning this table.
  __scoped_atomic_store_n(&EntryPointToTraceFunctionAddrMapSize, Old + N,
                          __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
}

__attribute__((device, used, constructor))
void initEntryPointToTraceFunctionAddrMap() {
  const std::uint32_t SeedN = EntryPointToTraceFunctionAddrMapSeedSize;
  // The enclosing kernel's code object is loaded (and its ctor run) before the
  // kernel is ever dispatched, so its seed entries count as static. A device
  // function's code object is loaded from the host miss callback while the
  // kernel's waves may be running: its globals are bound to the kernel's, the
  // table is already initialized, and its entries are appended as dynamic.
  const bool FirstInit =
      __scoped_atomic_load_n(&EntryPointToTraceFunctionAddrMapInitialized,
                             __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) == 0u;
  if (FirstInit) {
    const std::size_t HashBytes =
        sizeof(LuthierPCUEntry) * LuthierPCUPass::MapHashCapacity;
    auto *H = static_cast<LuthierPCUEntry *>(malloc(HashBytes));
    if (H != nullptr)
      __builtin_memset(H, 0, HashBytes);
    __scoped_atomic_store_n(&EntryPointToTraceFunctionAddrMapHash, H,
                            __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    __scoped_atomic_store_n(&EntryPointToTraceFunctionAddrMapStaticSize, SeedN,
                            __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    __scoped_atomic_store_n(&EntryPointToTraceFunctionAddrMapInitialized, 1u,
                            __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  }
  appendToEntryPointToTraceFunctionAddrMap(EntryPointToTraceFunctionAddrMapSeed,
                                           SeedN, /*Dynamic=*/!FirstInit);
}

__attribute__((device, used, destructor))
void finiEntryPointToTraceFunctionAddrMap() {
  for (unsigned Seg = 0; Seg < LuthierPCUPass::MapNumSegments; ++Seg) {
    if (EntryPointToTraceFunctionAddrMapSegments[Seg] != nullptr) {
      free(EntryPointToTraceFunctionAddrMapSegments[Seg]);
      EntryPointToTraceFunctionAddrMapSegments[Seg] = nullptr;
    }
  }
  if (EntryPointToTraceFunctionAddrMapHash != nullptr) {
    free(EntryPointToTraceFunctionAddrMapHash);
    EntryPointToTraceFunctionAddrMapHash = nullptr;
  }
  EntryPointToTraceFunctionAddrMapSize = 0;
  EntryPointToTraceFunctionAddrMapStaticSize = 0;
  EntryPointToTraceFunctionAddrMapInitialized = 0;
}

// ROCm device libraries' host-function-call hostcall entrypoint.
using __luthier_ockl_long2 =
    long __attribute__((ext_vector_type(2)));

extern "C" __attribute__((device)) __luthier_ockl_long2
__ockl_call_host_function(unsigned long fptr, unsigned long arg0,
                          unsigned long arg1, unsigned long arg2,
                          unsigned long arg3, unsigned long arg4,
                          unsigned long arg5, unsigned long arg6);

__attribute__((device, used)) void
patchRegSingle(llvm::MCRegister Reg, std::uint64_t FnHandleAddr) {
  LUTHIER_PCU_PROF_BEGIN_INV(PCUProfOutsideHook);
  LUTHIER_PCU_PROF_BEGIN(PCUProfHookSingle);
  luthier::writeReg<std::uint64_t>(Reg, FnHandleAddr);
  LUTHIER_PCU_PROF_END(PCUProfHookSingle);
  LUTHIER_PCU_PROF_END_INV(PCUProfOutsideHook);
}


/// Shared fallback body used by every explicit instantiation of
/// \c Parser::patchRegMulti once its compile-time candidate list has been
/// exhausted. Probes the runtime table's hash index without any lock (see
/// \c PatchPCUsagesPass::getMapHashSlot) and on a miss hands the trace
/// address to the host callback, which serializes misses, instruments and
/// loads the callee once, and returns its handle.
__attribute__((always_inline, device)) inline void
patchRegMultiFallback(llvm::MCRegister DstReg, std::uint64_t Cur,
                      std::uint64_t HostFnPtr) {
  LUTHIER_PCU_PROF_BEGIN(PCUProfWalk);
  // Acquire-load the published count at agent scope. It pairs with the
  // writer's release store, which makes the hash slots it wrote before it
  // visible — including ones published by a different dispatch (the ctor of a
  // device function loaded after this wave started). The probes below are
  // relaxed atomics so the compiler cannot serve them from the incoherent
  // scalar cache.
  (void)__scoped_atomic_load_n(&EntryPointToTraceFunctionAddrMapSize,
                               __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
  const LuthierPCUEntry *H = __scoped_atomic_load_n(
      &EntryPointToTraceFunctionAddrMapHash, __ATOMIC_RELAXED,
      __MEMORY_SCOPE_DEVICE);
  if (H != nullptr && !(LuthierPCUProfMask & PCUProfForceMiss)) {
    const std::uint32_t Mask = LuthierPCUPass::MapHashCapacity - 1u;
    std::uint32_t Slot = LuthierPCUPass::getMapHashSlot(Cur);
    for (std::uint32_t Probe = 0; Probe < LuthierPCUPass::MapHashCapacity;
         ++Probe, Slot = (Slot + 1u) & Mask) {
      const std::uint64_t Key = __scoped_atomic_load_n(
          &H[Slot].TraceAddr, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
      if (Key == 0)
        break; // empty slot: not indexed
      if (Key != Cur)
        continue;
      const std::uint64_t Stored = __scoped_atomic_load_n(
          &H[Slot].FnHandleAddr, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
      if (Stored == 0)
        break; // key visible before its value: let the host resolve it
      LUTHIER_PCU_PROF_END(PCUProfWalk);
      // An entry appended after the kernel's own seed can point at code
      // loaded after this wave started, whose lines this CU's instruction
      // cache may still hold stale. s_icache_inv only affects the issuing CU,
      // so every wave that resolves such an entry has to issue it.
      if (Stored & LuthierPCUPass::MapHashDynamicBit)
        LUTHIER_PCU_ICACHE_INV();
      LUTHIER_PCU_PROF_BEGIN(PCUProfWriteRes);
      const std::uint64_t Handle = Stored & ~LuthierPCUPass::MapHashDynamicBit;
      const unsigned HandleLo = __builtin_amdgcn_readfirstlane(
          static_cast<unsigned>(Handle & 0xffffffffu));
      const unsigned HandleHi =
          __builtin_amdgcn_readfirstlane(static_cast<unsigned>(Handle >> 32));
      luthier::writeReg<std::uint64_t>(
          DstReg, (static_cast<std::uint64_t>(HandleHi) << 32) |
                      static_cast<std::uint64_t>(HandleLo));
      LUTHIER_PCU_PROF_END(PCUProfWriteRes);
      return;
    }
  }
  LUTHIER_PCU_PROF_END(PCUProfWalk);
  LUTHIER_PCU_PROF_BEGIN(PCUProfMiss);

  // Miss: hand off to the host. No lock is held: concurrent misses on the
  // same address each issue a hostcall, and the host callback serializes them
  // and re-checks the table, so only the first one instruments and loads the
  // callee (whose ctor appends it to the table).
  const auto DispatchPacketAddr =
      reinterpret_cast<unsigned long>(__builtin_amdgcn_dispatch_ptr());
  // The hostcall is issued from a single lane, but the single lane comes from
  // \c PayloadLaneMode::SingleLane rather than from a \c __lane_id() guard.
  // It matters that only one lane runs it: the FUNCTION_CALL service answers
  // *per active lane* — HostcallBuffer::processPackets walks the packet's
  // ActiveMask and invokes the host function once for every set bit — so a
  // wave-wide call would run the resolver popcount(exec) times.
  __luthier_ockl_long2 Result = __ockl_call_host_function(
      HostFnPtr, static_cast<unsigned long>(Cur), DispatchPacketAddr,
      reinterpret_cast<unsigned long>(&EntryPointToTraceFunctionAddrMapSegments),
      reinterpret_cast<unsigned long>(&EntryPointToTraceFunctionAddrMapSize),
      0, 0, 0);
  auto Handle = static_cast<std::uint64_t>(Result[0]);
  // The host answers 0 when it could not instrument, load or publish the
  // callee. Branching through it would only surface later as an opaque page
  // fault at address 0, so trap here instead; the host callback has already
  // reported why. Only one lane is active, so the branch is wave-uniform.
  if (Handle == 0)
    __builtin_trap();
  // The hostcall's side effect may be that the host loads a *new code object*
  // holding the callee this wave is about to branch to, so this CU's
  // instruction cache can hold stale lines covering it. Invalidate before the
  // resolved handle is installed and branched through.
  LUTHIER_PCU_ICACHE_INV();
  // Pull the answer out of the one active lane; \c DstReg is a scalar
  // register, so the value written has to be wave-uniform.
  const unsigned HandleLo = __builtin_amdgcn_readfirstlane(
      static_cast<unsigned>(Handle & 0xffffffffu));
  const unsigned HandleHi =
      __builtin_amdgcn_readfirstlane(static_cast<unsigned>(Handle >> 32));
  luthier::writeReg<std::uint64_t>(
      DstReg, (static_cast<std::uint64_t>(HandleHi) << 32) |
                  static_cast<std::uint64_t>(HandleLo));
  LUTHIER_PCU_PROF_END(PCUProfMiss);
}


//===----------------------------------------------------------------------===//
// Variadic-template multi-target hook definition + explicit instantiations
// for pack sizes 1..5.
//===----------------------------------------------------------------------===//

template <typename... Pairs>
__attribute__((device, used)) void patchRegMulti(
    llvm::MCRegister SrcReg, llvm::MCRegister DstReg, std::uint64_t HostFnPtr,
    Pairs... Ps) {
  LUTHIER_PCU_PROF_BEGIN_INV(PCUProfOutsideHook);
  LUTHIER_PCU_PROF_BEGIN(PCUProfHookMulti);
  LUTHIER_PCU_PROF_BEGIN(PCUProfReadReg);
  const auto Cur = luthier::readReg<std::uint64_t>(SrcReg);
  LUTHIER_PCU_PROF_END(PCUProfReadReg);
  LUTHIER_PCU_PROF_BEGIN(PCUProfStatic);
  // Fold expression over the parameter pack: for every pair, check
  // \c TraceAddr against \c Cur; on a match, write \c FnHandleAddr and
  // fold-return \c true so the \c || short-circuits the remaining pairs.
  // The whole check collapses to a straight-line sequence of compares +
  // conditional writes — no stack-materialized array, no loop counter.
  const bool Matched =
      ((Ps.TraceAddr == Cur &&
        (luthier::writeReg<std::uint64_t>(DstReg, Ps.FnHandleAddr), true)) ||
       ...);
  LUTHIER_PCU_PROF_END(PCUProfStatic);
  if (!Matched)
    patchRegMultiFallback(DstReg, Cur, HostFnPtr);
  LUTHIER_PCU_PROF_END(PCUProfHookMulti);
  LUTHIER_PCU_PROF_END_INV(PCUProfOutsideHook);
}


// Force emission of each specialization.
template __attribute__((device, used)) void
patchRegMulti<luthier::PatchPCUsagesPass::EntryPointTraceFunctionEntry>(llvm::MCRegister, llvm::MCRegister, std::uint64_t,
                                  luthier::PatchPCUsagesPass::EntryPointTraceFunctionEntry);
template __attribute__((device, used)) void
patchRegMulti<
    luthier::PatchPCUsagesPass::EntryPointTraceFunctionEntry, luthier::PatchPCUsagesPass::EntryPointTraceFunctionEntry>(
    llvm::MCRegister, llvm::MCRegister, std::uint64_t, luthier::PatchPCUsagesPass::EntryPointTraceFunctionEntry,
    luthier::PatchPCUsagesPass::EntryPointTraceFunctionEntry);
template __attribute__((device, used)) void
patchRegMulti<
    luthier::PatchPCUsagesPass::EntryPointTraceFunctionEntry, luthier::PatchPCUsagesPass::EntryPointTraceFunctionEntry,
    luthier::PatchPCUsagesPass::EntryPointTraceFunctionEntry>(
    llvm::MCRegister, llvm::MCRegister, std::uint64_t, luthier::PatchPCUsagesPass::EntryPointTraceFunctionEntry,
    luthier::PatchPCUsagesPass::EntryPointTraceFunctionEntry, luthier::PatchPCUsagesPass::EntryPointTraceFunctionEntry);
template __attribute__((device, used)) void
patchRegMulti<
    luthier::PatchPCUsagesPass::EntryPointTraceFunctionEntry, luthier::PatchPCUsagesPass::EntryPointTraceFunctionEntry,
    luthier::PatchPCUsagesPass::EntryPointTraceFunctionEntry, luthier::PatchPCUsagesPass::EntryPointTraceFunctionEntry>(
    llvm::MCRegister, llvm::MCRegister, std::uint64_t, luthier::PatchPCUsagesPass::EntryPointTraceFunctionEntry,
    luthier::PatchPCUsagesPass::EntryPointTraceFunctionEntry, luthier::PatchPCUsagesPass::EntryPointTraceFunctionEntry,
    luthier::PatchPCUsagesPass::EntryPointTraceFunctionEntry);
template __attribute__((device, used)) void
patchRegMulti<
    luthier::PatchPCUsagesPass::EntryPointTraceFunctionEntry, luthier::PatchPCUsagesPass::EntryPointTraceFunctionEntry,
    luthier::PatchPCUsagesPass::EntryPointTraceFunctionEntry, luthier::PatchPCUsagesPass::EntryPointTraceFunctionEntry,
    luthier::PatchPCUsagesPass::EntryPointTraceFunctionEntry>(
    llvm::MCRegister, llvm::MCRegister, std::uint64_t, luthier::PatchPCUsagesPass::EntryPointTraceFunctionEntry,
    luthier::PatchPCUsagesPass::EntryPointTraceFunctionEntry, luthier::PatchPCUsagesPass::EntryPointTraceFunctionEntry,
    luthier::PatchPCUsagesPass::EntryPointTraceFunctionEntry, luthier::PatchPCUsagesPass::EntryPointTraceFunctionEntry);

} // namespace


#ifndef __HIP_DEVICE_COMPILE__

namespace luthier {

//===----------------------------------------------------------------------===//
// Helpers
//===----------------------------------------------------------------------===//


/// Read the trace-instruction address recorded on an IR Instruction via
/// `MD_pcsections`
static std::optional<std::uint64_t> getIRTraceAddr(const llvm::Instruction *I) {
  auto *MD = llvm::dyn_cast_or_null<TargetMachineInstrMDNode>(
      I->getMetadata(llvm::LLVMContext::MD_pcsections));
  if (!MD)
    return std::nullopt;
  return MD->getTraceInstrAddress();
}

/// Reads the trace address off a MachineInstr's `TargetMachineInstrMDNode`.
static std::optional<std::uint64_t> getMITraceAddr(const llvm::MachineInstr &MI) {
  if (auto *MD = TargetMachineInstrMDNode::getInstrMDNodeIfExists(MI))
    return MD->getTraceInstrAddress();
  return std::nullopt;
}

/// Callgraph-derived resolution for a single trace site. If the site is
/// direct (single, fully-determined target), the payload should be the
/// `patchRegSingle` shape; otherwise the callee list becomes a codegen-time
/// constant table.

namespace {

struct SiteResolution {
  llvm::SmallVector<llvm::Function *, 4> Targets;
  bool IsIncomplete{true};
};
}

/// Build a `trace-addr → SiteResolution` map by walking every CallInst the
/// PrototypeCallGraph produced targets for and pulling each CallInst's
/// trace address out of its `MD_pcsections` metadata.
static llvm::DenseMap<std::uint64_t, SiteResolution>
buildTraceAddrIndex(const PrototypeCallGraph &CG) {
  llvm::DenseMap<std::uint64_t, SiteResolution> Out;
  for (const auto &Entry : CG.call_targets()) {
    llvm::CallInst *CI = Entry.first;
    auto Addr = getIRTraceAddr(CI);
    if (!Addr)
      continue;
    SiteResolution R;
    R.Targets.assign(Entry.second.begin(), Entry.second.end());
    R.IsIncomplete = CG.containsIncompleteCallSite(CI);
    Out[*Addr] = std::move(R);
  }
  return Out;
}

/// Find a dead SGPR pair at `MI` for use as a scavenged jump-target register
/// for `S_SETPC_B64` / `S_SWAPPC_B64` / `S_CALL_B64` / `S_ADD_PC_I64`
/// rewrites. Liveness is taken just after \p MI ; pairs overlapping any
/// register in \p Exclude are skipped regardless (e.g. the app's jump-target
/// register, which the payload reads, and a swappc's return-address pair,
/// which is materialized before the jump).
static llvm::MCRegister
scavengeSReg64PairAt(const llvm::MachineInstr &MI, const IPPredicatedCFG &IPCFG,
                     const IPPredicatedLiveness &IPLiveness,
                     llvm::ArrayRef<llvm::MCRegister> Exclude = {}) {
  const llvm::MachineFunction &MF = *MI.getMF();
  const auto &ST = MF.getSubtarget();
  const auto &TRI = *ST.getRegisterInfo();
  const llvm::MachineRegisterInfo &MRI = MF.getRegInfo();
  const llvm::MachineBasicBlock &MBB = *MI.getParent();

  llvm::LivePhysRegs Live(TRI);

  // Live-outs of MBB = ⋃ live-ins(succ PMBB), summing Active + Inactive
  // partitions from IPPredicatedLiveness for every successor of the
  // enclosing PMBB.
  if (!MBB.empty()) {
    const PredicatedMachineBasicBlock &PMBB =
        const_cast<IPPredicatedCFG &>(IPCFG).getPredMBB(MBB.front());
    for (const PredicatedMachineBasicBlock &SuccPMBB : PMBB.successors()) {
      if (const llvm::LivePhysRegs *ActiveLI =
              IPLiveness.getPMBBActiveLiveIns(SuccPMBB)) {
        for (llvm::MCPhysReg R : *ActiveLI)
          Live.addReg(R);
      }
      if (const llvm::LivePhysRegs *InactiveLI =
              IPLiveness.getPMBBInactiveLiveIns(SuccPMBB)) {
        for (llvm::MCPhysReg R : *InactiveLI)
          Live.addReg(R);
      }
    }
  }

  for (auto It = MBB.rbegin(); It != MBB.rend() && &*It != &MI; ++It)
    Live.stepBackward(*It);

  for (llvm::MCPhysReg Reg : llvm::AMDGPU::SReg_64RegClass) {
    if (llvm::any_of(Exclude, [&](llvm::MCRegister X) {
          return X && TRI.regsOverlap(X, Reg);
        }))
      continue;
    if (Live.available(MRI, Reg))
      return llvm::MCRegister(Reg);
  }
  return llvm::MCRegister();
}

/// Emit `S_MOV_B32 dst.sub0, imm_lo; S_MOV_B32 dst.sub1, imm_hi` before
/// `InsertBefore` in `MBB`.
void emitMaterialize64BitImm(llvm::MachineBasicBlock &MBB,
                             llvm::MachineInstr &InsertBefore,
                             llvm::MCRegister DstPair, std::uint64_t Imm,
                             const llvm::TargetInstrInfo &TII,
                             const llvm::TargetRegisterInfo &TRI) {
  const llvm::DebugLoc DL = InsertBefore.getDebugLoc();
  llvm::MCRegister Sub0 = TRI.getSubReg(DstPair, llvm::AMDGPU::sub0);
  llvm::MCRegister Sub1 = TRI.getSubReg(DstPair, llvm::AMDGPU::sub1);
  const std::uint32_t Lo = static_cast<std::uint32_t>(Imm & 0xFFFFFFFFu);
  const std::uint32_t Hi = static_cast<std::uint32_t>(Imm >> 32);
  llvm::MachineFunction &MF = *InsertBefore.getMF();
  // Propagate the source MI's PC-sections MDNode (\c TargetMachineInstrMDNode)
  // onto every replacement MI so downstream analyses that key off the trace
  // metadata (\c PrototypeCallGraph, \c TargetModuleBranchRelaxation, …) still
  // see the same trace address / relaxation flag / retranslation bit on the
  // rewritten code.
  llvm::MDNode *TraceMD = InsertBefore.getPCSections();
  auto NewLo =
      llvm::BuildMI(MBB, InsertBefore, DL, TII.get(llvm::AMDGPU::S_MOV_B32),
                    Sub0)
          .addImm(static_cast<std::int64_t>(Lo));
  auto NewHi =
      llvm::BuildMI(MBB, InsertBefore, DL, TII.get(llvm::AMDGPU::S_MOV_B32),
                    Sub1)
          .addImm(static_cast<std::int64_t>(Hi));
  if (TraceMD) {
    NewLo->setPCSections(MF, TraceMD);
    NewHi->setPCSections(MF, TraceMD);
  }
}

//===----------------------------------------------------------------------===//
// EntryPointToTraceFunctionAddrMap global emission
//===----------------------------------------------------------------------===//

/// Remove every entry in \p CtorArrayGV (\c @llvm.global_ctors or
/// \c @llvm.global_dtors) that references \p Target, then eliminate the
/// array if the removal leaves it empty. Called when the pass has to strip
/// the HIP-native ctor/dtor for the device-function-entry case.
///
/// The array's shape is \c \[N x { i32, void()*, i8* }\]; slot 1 of each
/// struct is the ctor/dtor function pointer.
static void removeFromCtorDtorArray(llvm::Module &M, llvm::StringRef ArrayName,
                             llvm::Function &Target) {
  llvm::GlobalVariable *GV = M.getNamedGlobal(ArrayName);
  if (!GV || !GV->hasInitializer())
    return;
  auto *Init = llvm::dyn_cast<llvm::ConstantArray>(GV->getInitializer());
  if (!Init)
    return;

  llvm::SmallVector<llvm::Constant *, 4> Keep;
  for (unsigned I = 0, E = Init->getNumOperands(); I != E; ++I) {
    auto *Entry = llvm::dyn_cast<llvm::ConstantStruct>(Init->getOperand(I));
    if (!Entry) {
      Keep.push_back(Init->getOperand(I));
      continue;
    }
    llvm::Constant *FnSlot = Entry->getOperand(1)->stripPointerCasts();
    if (FnSlot == &Target)
      continue; // drop
    Keep.push_back(Entry);
  }

  llvm::Type *EltTy = Init->getType()->getElementType();
  if (Keep.empty()) {
    // Nothing left — retire the array entirely.
    GV->eraseFromParent();
    return;
  }
  auto *NewATy = llvm::ArrayType::get(EltTy, Keep.size());
  auto *NewInit = llvm::ConstantArray::get(NewATy, Keep);
  auto *NewGV = new llvm::GlobalVariable(
      M, NewATy, /*isConstant=*/false, GV->getLinkage(), NewInit,
      "" /*rename below*/, GV, GV->getThreadLocalMode(),
      GV->getAddressSpace());
  NewGV->takeName(GV);
  NewGV->copyAttributesFrom(GV);
  GV->eraseFromParent();
}

/// Populate \c EntryPointToTraceFunctionAddrMapSeed and
/// \c EntryPointToTraceFunctionAddrMapSeedSize on the IModule from the
/// set of already-discovered trace Functions in the target module.
/// Emits a fresh constant \c [N x EntryPointTraceFunctionEntry] global at address
/// space 4 holding each Function's \c (TraceAddr, FnHandleAddr) pair and
/// rewrites the seed pointer's initializer to reference it.
///
/// Called for a kernel entry point that can still reach the runtime
/// fallback, and for a device-function entry point. The latter owns no
/// runtime table of its own — the enclosing kernel's module allocated it —
/// but its seed is exactly the (TraceAddr, FnHandleAddr) pair that its
/// ctor appends to that table at load time, which is how the runtime
/// resolver learns where the instrumented device function lives.
llvm::Error PatchPCUsagesPass::emitEntryPointSeed(
    Prototype &P) const {
  llvm::Module &IModule = P.getInstrumentationModule();
  llvm::Module &TM = P.getTargetModule();
  llvm::LLVMContext &Ctx = IModule.getContext();

  auto SeedPtrGV = OffloadParser->getLLVMHandle<llvm::GlobalVariable>(IModule,
      &EntryPointToTraceFunctionAddrMapSeed);
  auto SeedSizeGV = OffloadParser->getLLVMHandle<llvm::GlobalVariable>(
      IModule,
      &EntryPointToTraceFunctionAddrMapSeedSize);

  if (!SeedPtrGV || !SeedSizeGV)
    return llvm::Error::success();

  llvm::Type *I32Ty = llvm::Type::getInt32Ty(Ctx);
  llvm::Type *I64Ty = llvm::Type::getInt64Ty(Ctx);
  llvm::StructType *EntryTy = llvm::StructType::get(Ctx, {I64Ty, I64Ty});

  // Walk the target module for every Function code discovery recorded an
  // entry point for — those are the codegen-time-discovered entry points,
  // a call's return-site continuation included.
  // Kernels are left out: their entry point is a kernel descriptor, which is
  // never the target of a jump. Code of the kernel that turns out to be
  // reachable again is lifted as a device function of its own and seeded
  // then.
  //
  // The seed's HandleC needs to end up as the address of the trace function's
  // definition in the linked object. Naming a target-module Function directly
  // in this IModule-owned initializer would embed a cross-module Function*
  // reference: LazyCallGraphAnalysis walks GlobalVariable initializers when
  // it builds the CG for a module (LazyCallGraph.cpp:192-206), so that Node
  // would land in IModule's CG with getParent() pointing at TargetModule. The
  // CGSCC pipeline then trips its assert that FAMProxy is cached on the SCC
  // function's parent module (CGSCCPassManager.cpp:683) — no MAM covering
  // TargetModule is in scope when the O3 pipeline runs on IModule.
  //
  // Instead, synthesize an extern-linkage declaration in IModule for each
  // target-module Function and reference the *declaration* here. The Node
  // stays inside IModule, and \c TargetModulePatcherPass later redirects the
  // declaration to the target-module definition via its existing
  // "same-name declaration ↔ definition" merge (see the loop at
  // TargetModulePatcherPass.cpp:2708-2740), leaving the seed initializer
  // pointing at the real function after module merge.
  llvm::SmallVector<llvm::Constant *, 8> Elts;
  for (llvm::Function &F : TM) {
    if (F.isDeclaration() || F.empty())
      continue;
    std::optional<EntryPoint> FnEP = getFunctionEntryPoint(F);
    if (!FnEP || FnEP->isKernel())
      continue;
    llvm::Constant *TraceC =
        llvm::ConstantInt::get(I64Ty, FnEP->getRawAddress());
    llvm::FunctionCallee IDecl = IModule.getOrInsertFunction(
        F.getName(), F.getFunctionType());
    // getOrInsertFunction returns a bitcast-wrapped Constant when the module
    // already has a same-named GV of a different type; both branches wrap a
    // Constant, so ptrtoint is always valid.
    llvm::Constant *HandleCallee =
        llvm::cast<llvm::Constant>(IDecl.getCallee());
    // Same DSO-local rationale as \c getOrInsertIModulePlaceholder: this
    // extern will be merged with the target-module definition of the
    // same name by \c TargetModulePatcherPass, so the symbol is in the
    // same DSO at link time and \c amdgpu-rel32 direct addressing is
    // both valid and needed (GOT-relative on a now-local symbol
    // triggers MC's "expected relocatable expression").
    if (auto *DeclFn = llvm::dyn_cast<llvm::Function>(HandleCallee))
      DeclFn->setDSOLocal(true);
    llvm::Constant *HandleC =
        llvm::ConstantExpr::getPtrToInt(HandleCallee, I64Ty);
    Elts.push_back(llvm::ConstantStruct::get(EntryTy, {TraceC, HandleC}));
  }

  const std::uint32_t N = static_cast<std::uint32_t>(Elts.size());

  // Emit the seed array at AS(4). Even when N == 0 we
  // still leave the seed pointer at nullptr and let the ctor observe
  // SeedSize == 0 — no need to reserve an empty array.
  if (N > 0) {
    llvm::ArrayType *ATy = llvm::ArrayType::get(EntryTy, N);
    llvm::Constant *Init = llvm::ConstantArray::get(ATy, Elts);
    auto *SeedArrGV = new llvm::GlobalVariable(
        IModule, ATy, /*isConstant=*/true,
        llvm::GlobalValue::PrivateLinkage, Init,
        "__luthier.relocatable_pc.seed_array", /*InsertBefore=*/nullptr,
        llvm::GlobalValue::NotThreadLocal, /*AddressSpace=*/4);
    // Point the constant-AS seed pointer at the new array. The array GV
    // lives in AS(4), so its type is `ptr addrspace(4)`, whereas
    // `EntryPointToTraceFunctionAddrMapSeed` is declared as a plain
    // `const EntryPointTraceFunctionEntry *` — a *generic* pointer that
    // merely happens to be stored in constant memory. Those two types
    // differ, so the initializer needs an explicit addrspacecast to the
    // pointer's own value type; assigning the AS(4) GV directly trips
    // GlobalVariable::setInitializer's type assertion.
    llvm::Constant *SeedArrC = SeedArrGV;
    if (SeedArrC->getType() != SeedPtrGV->getValueType())
      SeedArrC = llvm::ConstantExpr::getAddrSpaceCast(
          SeedArrC, SeedPtrGV->getValueType());
    SeedPtrGV->setInitializer(SeedArrC);
  }
  SeedSizeGV->setInitializer(llvm::ConstantInt::get(I32Ty, N));
  return llvm::Error::success();
}

/// Re-point a device-function prototype's runtime-resolver globals at the
/// enclosing kernel's code object.
///
/// A device-function prototype is only ever produced by
/// \c runInstrumentationPipelineForDeviceFunction, i.e. the runtime resolver
/// servicing a miss for a callee reached from an already-instrumented kernel.
/// The resolver table itself belongs to that kernel's code object: its ctor
/// allocated it, its waves take the lock, and the host reads it back through
/// the addresses that kernel's waves hand over in the hostcall. This object
/// must therefore *use* that table, not stand up a second one.
///
/// So the four table globals are demoted to declarations, which
/// \c InstrumentedKernelLoaderAndLauncher binds to the enclosing kernel's
/// definitions via \c hsa_executable_agent_global_variable_define. Leaving
/// them as definitions is wrong twice over: with binding in place the load
/// fails outright with \c HSA_STATUS_ERROR_VARIABLE_ALREADY_DEFINED, and
/// without it the ctor happily seeds a private table that no wave and no host
/// readback ever consults, so the resolver reports "no map entry" forever.
///
/// The two seed globals go the other way. They are this object's own
/// contribution — the (trace address → instrumented handle) pair its ctor
/// appends — and every instrumented object carries a same-named pair. They get
/// local binding so each object reads its own seed instead of colliding with,
/// or being resolved to, the enclosing kernel's.
llvm::Error
PatchPCUsagesPass::bindRuntimeTableToEnclosingKernel(Prototype &P) const {
  llvm::Module &IModule = P.getInstrumentationModule();

  /// Turn a definition into a declaration the loader can bind externally.
  llvm::SmallPtrSet<llvm::Constant *, 4> Externalized;
  auto ExternalizeGV = [&](auto *Handle) -> llvm::Error {
    auto GV = OffloadParser->getLLVMHandle<llvm::GlobalVariable>(IModule, Handle);
    if (GV == nullptr)
      return llvm::Error::success();
    GV->setInitializer(nullptr);
    GV->setLinkage(llvm::GlobalValue::ExternalLinkage);
    // An imported symbol has to stay externally visible for the loader's
    // variable-define to find it; protected visibility would bind it to this
    // object and defeat the whole point.
    GV->setVisibility(llvm::GlobalValue::DefaultVisibility);
    // Clearing linkage and visibility is not enough on its own: dso_local is
    // its own bit, and it is the one ISel consults when it picks an addressing
    // mode. Left set, ISel keeps emitting the direct
    // S_GETPC_B64 / S_ADD_U32 / S_ADDC_U32 sequence with amdgpu-rel32 target
    // flags, which cannot reference a symbol this object does not define —
    // ld.lld rejects it with "relocation R_AMDGPU_REL32_LO cannot be used
    // against symbol ...; recompile with -fPIC". Cleared, ISel emits the
    // GOT-indirect form by itself, which is what an imported variable needs.
    // This runs before the instrumentation module's ISel, so the choice is
    // still open.
    GV->setDSOLocal(false);
    Externalized.insert(GV);
    LLVM_DEBUG(llvm::dbgs()
               << "[PatchPCUsagesPass]   externalized runtime-table global '"
               << GV->getName() << "'\n");
    return llvm::Error::success();
  };
  // The four table globals are the ones that matter semantically, but this
  // pass has just linked its own parser module into the IModule, which brings
  // that module's globals along — its HIP per-TU \c __hip_cuid_* marker among
  // them. Those are definitions the enclosing kernel's code object already
  // carries too, so they collide on load exactly the same way. Demote every
  // externally-visible definition rather than enumerating them.
  //
  // The seed pair is the exception in the other direction: those are this
  // object's own contribution and \c emitEntryPointSeed just gave them
  // initializers, so they are collected first and skipped here, then given
  // local binding below.
  llvm::SmallPtrSet<const llvm::GlobalVariable *, 2> SeedGVs;
  auto CollectSeedGV = [&](auto *Handle) -> llvm::Error {
    auto *GV = OffloadParser->getLLVMHandle<llvm::GlobalVariable>(IModule, Handle);
    if (GV)
      SeedGVs.insert(GV);
    return llvm::Error::success();
  };
  LUTHIER_RETURN_ON_ERROR(CollectSeedGV(
      &EntryPointToTraceFunctionAddrMapSeed));
  LUTHIER_RETURN_ON_ERROR(CollectSeedGV(
      &EntryPointToTraceFunctionAddrMapSeedSize));

  for (llvm::GlobalVariable &GV : IModule.globals()) {
    if (GV.isDeclaration() || GV.hasLocalLinkage() || SeedGVs.contains(&GV) ||
        GV.getName().starts_with("llvm."))
      continue;
    GV.setInitializer(nullptr);
    GV.setLinkage(llvm::GlobalValue::ExternalLinkage);
    GV.setVisibility(llvm::GlobalValue::DefaultVisibility);
    GV.setDSOLocal(false);
    Externalized.insert(&GV);
    LLVM_DEBUG(llvm::dbgs()
               << "[PatchPCUsagesPass]   externalized device global '"
               << GV.getName() << "'\n");
  }

  // `@llvm.used` / `@llvm.compiler.used` only pin definitions; a declaration
  // left listed there is not a well-formed member.
  llvm::removeFromUsedLists(IModule, [&](llvm::Constant *C) {
    return C && Externalized.contains(C->stripPointerCasts());
  });

  /// Give this object's own seed local binding.
  auto LocalizeGV = [&](auto *Handle) -> llvm::Error {
    auto *GV = OffloadParser->getLLVMHandle<llvm::GlobalVariable>(IModule, Handle);
    if (GV == nullptr || GV->isDeclaration())
      return llvm::Error::success();
    GV->setLinkage(llvm::GlobalValue::InternalLinkage);
    GV->setVisibility(llvm::GlobalValue::DefaultVisibility);
    // Local binding is by definition not preemptible, so the direct
    // addressing ISel already uses for it stays correct.
    GV->setDSOLocal(true);
    // Local binding makes the codegen-time initializer this object's own, so
    // the "someone outside writes this" marking no longer applies. It also
    // has to go for the initializer to survive: the loader would otherwise be
    // entitled to overwrite it.
    GV->setExternallyInitialized(false);
    LLVM_DEBUG(llvm::dbgs()
               << "[PatchPCUsagesPass]   localized seed global '"
               << GV->getName() << "'\n");
    return llvm::Error::success();
  };
  LUTHIER_RETURN_ON_ERROR(LocalizeGV(
      &EntryPointToTraceFunctionAddrMapSeed));
  LUTHIER_RETURN_ON_ERROR(LocalizeGV(
      &EntryPointToTraceFunctionAddrMapSeedSize));
  return llvm::Error::success();
}

/// Emit the codegen-time seed, keeping
/// \c initEntryPointToTraceFunctionAddrMap alive, in either of the two
/// cases that need the runtime table:
///
///  - A kernel entry point whose callgraph still has indirect edges the
///    runtime resolver has to serve, so a wave can reach the fallback.
///
///  - A device-function entry point. Such a prototype only ever comes from
///    \c runInstrumentationPipelineForDeviceFunction, i.e. the runtime
///    resolver servicing a miss: the host loads this object *because* its
///    ctor is what publishes this device function's
///    (trace address → instrumented handle) pair into the enclosing
///    kernel's already-allocated table, via the ctor's extend-into-place
///    branch. Stripping the ctor here leaves the entry unpublished, so the
///    resolver reports "no map entry ... after load", the wave misses
///    again, and the host callback re-instruments and re-loads forever.
///    The device function does not need the table for *itself* — it needs
///    the ctor to hand its mapping to whoever asked for it.
///
/// Only a kernel entry point whose callgraph is fully recovered and
/// consists solely of single-target direct edges has nothing to serve and
/// nothing to publish. In that one case strip
/// \c initEntryPointToTraceFunctionAddrMap,
/// \c finiEntryPointToTraceFunctionAddrMap, and both seed globals from
/// the IModule (plus their \c @llvm.global_ctors / \c @llvm.global_dtors
/// entries) — no wave ever hits the fallback path, and the runtime table +
/// spinlock become pure dead weight.
llvm::Error PatchPCUsagesPass::handleEntryPointToTraceFunctionAddrMapCtorDtor(
    Prototype &P, const EntryPoint &EP, const PrototypeCallGraph &CG) const {
  const bool AllSingleTargetAndFullyRecovered =
      CG.isFullyRecovered() &&
      llvm::all_of(CG.call_targets(), [](const auto &Entry) {
        return Entry.second.size() == 1;
      });

  if (!EP.isKernel() || !AllSingleTargetAndFullyRecovered) {
    LUTHIER_RETURN_ON_ERROR(emitEntryPointSeed(P));
    if (!EP.isKernel())
      LUTHIER_RETURN_ON_ERROR(
          bindRuntimeTableToEnclosingKernel(P));
    return llvm::Error::success();
  }

  llvm::Module &IModule = P.getInstrumentationModule();

  // Collect the four Parser globals we're about to drop so we can strip
  // them from `@llvm.used` / `@llvm.compiler.used`
  llvm::SmallPtrSet<llvm::Constant *, 8> ToUnpin;
  auto CollectByShadowHandleFn = [&](auto *Handle) -> llvm::Error {
    if (auto *F = OffloadParser->getLLVMHandle<llvm::Function>(IModule, Handle))
      ToUnpin.insert(F);
    return llvm::Error::success();
  };
  auto CollectByShadowHandleGV = [&](auto *Handle) -> llvm::Error {
    auto *GV = OffloadParser->getLLVMHandle<llvm::GlobalVariable>(IModule, Handle);
    if (GV)
      ToUnpin.insert(GV);
    return llvm::Error::success();
  };
  LUTHIER_RETURN_ON_ERROR(CollectByShadowHandleFn(
      &initEntryPointToTraceFunctionAddrMap));
  LUTHIER_RETURN_ON_ERROR(CollectByShadowHandleFn(
      &finiEntryPointToTraceFunctionAddrMap));
  LUTHIER_RETURN_ON_ERROR(CollectByShadowHandleGV(
      &EntryPointToTraceFunctionAddrMapSeed));
  LUTHIER_RETURN_ON_ERROR(CollectByShadowHandleGV(
      &EntryPointToTraceFunctionAddrMapSeedSize));
  llvm::removeFromUsedLists(IModule, [&](llvm::Constant *C) {
    return C && ToUnpin.contains(C->stripPointerCasts());
  });

  auto EraseByShadowHandle = [&](auto *Handle, llvm::StringRef ArrayName)
      -> llvm::Error {
    if (auto *F = OffloadParser->getLLVMHandle<llvm::Function>(IModule, Handle)) {
      removeFromCtorDtorArray(IModule, ArrayName, *F);
      // `replaceAllUsesWith` with `nullptr` isn't valid on Functions
      // (their pointer type is fixed), but at this point the only
      // remaining uses are the `@llvm.global_ctors`/`@llvm.global_dtors`
      // struct entries we just stripped, plus the `@llvm.used` /
      // `@llvm.compiler.used` slots the sweep above dropped. Force-erase
      // the body: it references malloc/free bodies from ROCm device
      // libs, and leaving it in the IModule keeps those bodies alive
      // through DCE and blows up downstream passes.
      F->deleteBody();
      F->eraseFromParent();
    }
    return llvm::Error::success();
  };

  LUTHIER_RETURN_ON_ERROR(EraseByShadowHandle(
      &initEntryPointToTraceFunctionAddrMap,
      "llvm.global_ctors"));
  LUTHIER_RETURN_ON_ERROR(EraseByShadowHandle(
      &finiEntryPointToTraceFunctionAddrMap,
      "llvm.global_dtors"));

  auto DropGVByShadowHandle = [&](auto *Handle) -> llvm::Error {
    auto *GV = OffloadParser->getLLVMHandle<llvm::GlobalVariable>(IModule, Handle);
    if (GV && GV->use_empty())
      GV->eraseFromParent();
    return llvm::Error::success();
  };
  LUTHIER_RETURN_ON_ERROR(DropGVByShadowHandle(
      &EntryPointToTraceFunctionAddrMapSeed));
  LUTHIER_RETURN_ON_ERROR(DropGVByShadowHandle(
      &EntryPointToTraceFunctionAddrMapSeedSize));
  return llvm::Error::success();
}

//===----------------------------------------------------------------------===//
// Codegen-time candidate-table emission for `patchRegMulti`
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// Payload argument marshaling
//===----------------------------------------------------------------------===//

/// Max number of compile-time candidate targets a single
/// \c PatchRegMultiHook<N> specialization supports; extra candidates fall
/// through to the runtime \c EntryPointToTraceFunctionAddrMap + hostcall path.
constexpr unsigned MaxMultiHookN = 5;

/// Return an extern-linkage IModule declaration standing in for the
/// target-module Function \p Target. Used when a payload's IR needs the
/// address of a target-module Function: naming \p Target directly in
/// IModule IR embeds a cross-module \c Function* whose \c getParent() no
/// longer matches the module its use lives in, which \c LazyCallGraphAnalysis
/// on IModule then materializes as an SCC-of-target-function Node and the
/// CGSCC pipeline chokes on at \c CGSCCPassManager.cpp:683.
///
/// The declaration keeps IModule's own IR self-contained. \c TargetModulePatcherPass
/// merges the two back together at the "definitions merge into TargetModule"
/// step (\c TargetModulePatcherPass.cpp:2716-2727), replacing every use of
/// this placeholder with \p Target and erasing the now-dead declaration.
static llvm::Constant *
getOrInsertIModulePlaceholder(llvm::Module &IModule, llvm::Function &Target) {
  llvm::FunctionCallee C =
      IModule.getOrInsertFunction(Target.getName(), Target.getFunctionType());
  auto *Handle = llvm::cast<llvm::Constant>(C.getCallee());
  // Mark the extern DSO-local. \c TargetModulePatcherPass will merge this
  // declaration into the target-module definition of the same name, so
  // by final link time the symbol is guaranteed to live in the same DSO
  // as any use we're planting here. Without this, ISel treats every
  // \c ptrtoint of the handle as an external reference and lowers it as
  // \c SI_PC_ADD_REL_OFFSET target-flags(amdgpu-gotprel32-lo/hi) followed
  // by a GOT load — a GOT-relative relocation that MC rejects at
  // assembly time (\c "expected relocatable expression") once the symbol
  // has become module-local after the merge. Setting \c dso_local
  // switches ISel to \c amdgpu-rel32 direct addressing, no GOT slot, and
  // the sequence stays valid across the merge with only the operand's
  // \c GlobalValue* remapped (which \c moveIModuleIntoTarget already
  // does for payload MFs).
  if (auto *F = llvm::dyn_cast<llvm::Function>(Handle))
    F->setDSOLocal(true);
  return Handle;
}

/// Build the `std::vector<PayloadArg>` for `patchRegSingle(Reg, FnAddr)`.
static llvm::SmallVector<PayloadArg, 2>
buildSingleArgs(llvm::Module &IModule, llvm::MCRegister Reg,
                llvm::Function *Target) {
  llvm::LLVMContext &Ctx = IModule.getContext();
  llvm::Type *I32Ty = llvm::Type::getInt32Ty(Ctx);
  llvm::Type *I64Ty = llvm::Type::getInt64Ty(Ctx);
  llvm::SmallVector<PayloadArg, 2> Args;
  Args.push_back(llvm::ConstantInt::get(I32Ty, Reg.id()));
  Args.push_back(llvm::ConstantExpr::getPtrToInt(
      getOrInsertIModulePlaceholder(IModule, *Target), I64Ty));
  return Args;
}

/// Build the args vector for a call to
/// \c Parser::patchRegMulti<EntryPointTraceFunctionEntry, ..., EntryPointTraceFunctionEntry>. Signature:
///   \c void(MCRegister SrcReg, MCRegister DstReg, uint64_t HostFnPtr,
///   EntryPointTraceFunctionEntry, ..., EntryPointTraceFunctionEntry).
///
/// HIP-Clang lowers each \c EntryPointTraceFunctionEntry by-value parameter on
/// the AMDGPU device ABI in one of two ways depending on how many previous
/// register-passed slots have been consumed:
///   1. \b Coerce: the struct's two \c i64 fields become two consecutive \c i64
///      scalar parameters (\c %Ps.coerce0, \c %Ps.coerce1). This is used until
///      the CC's coerced-scalar register budget is exhausted.
///   2. \b Byref: the remaining struct(s) become a single
///      \c ptr addrspace(5) byref parameter, and the callee reads the fields
///      through that pointer. The caller (this builder) allocates a stack slot,
///      stores the pair, and passes the pointer.
/// The exact split (e.g. first 3 coerced + rest byref for N=4/5) is decided by
/// Clang's AMDGPU ABI and can shift between compiler versions, so we walk
/// \c Hook 's actual \c FunctionType parameter list and dispatch per param.
///
/// A \c nullptr \c Targets[I] entry (the zero-real-candidates stand-in) becomes
/// the \c i64 sentinel \c 0 for the \c FnHandleAddr field — matching the
/// device-side check `TraceAddr == Cur`, which cannot match a legitimate
/// non-zero trace address.
///
/// Byref allocas are inserted through \p Builder, so this must be called from
/// inside the injected payload's build callback (the lambda passed to
/// \c Prototype::createInjectedPayload).
static llvm::SmallVector<llvm::Value *, 8>
buildMultiHookArgs(llvm::Module &IModule, llvm::Function &Hook,
                   llvm::MCRegister SrcReg, llvm::MCRegister DstReg,
                   llvm::ArrayRef<llvm::Function *> Targets,
                   llvm::ArrayRef<std::uint64_t> TraceAddrs,
                   std::uint64_t HostFnPtr,
                   llvm::IRBuilderBase &Builder) {
  assert(Targets.size() == TraceAddrs.size() &&
         "targets and trace addresses must be same length");
  llvm::LLVMContext &Ctx = IModule.getContext();
  llvm::Type *I32Ty = llvm::Type::getInt32Ty(Ctx);
  llvm::Type *I64Ty = llvm::Type::getInt64Ty(Ctx);
  llvm::FunctionType *FTy = Hook.getFunctionType();

  llvm::SmallVector<llvm::Value *, 8> Args;
  Args.push_back(llvm::ConstantInt::get(I32Ty, SrcReg.id()));
  Args.push_back(llvm::ConstantInt::get(I32Ty, DstReg.id()));
  Args.push_back(llvm::ConstantInt::get(I64Ty, HostFnPtr));

  // Params 0..2 are SrcReg + DstReg + HostFnPtr; the rest are the
  // EntryPointTraceFunctionEntry pack.
  unsigned ParamIdx = 3;
  const unsigned NumParams = FTy->getNumParams();
  for (unsigned I = 0, E = Targets.size(); I != E; ++I) {
    llvm::Constant *TraceC = llvm::ConstantInt::get(I64Ty, TraceAddrs[I]);
    // Same placeholder trick as buildSingleArgs — see the note there.
    llvm::Constant *HandleC =
        Targets[I]
            ? llvm::ConstantExpr::getPtrToInt(
                  getOrInsertIModulePlaceholder(IModule, *Targets[I]), I64Ty)
            : llvm::ConstantInt::get(I64Ty, 0);

    assert(ParamIdx < NumParams && "ran off the end of the hook's params");
    llvm::Type *NextTy = FTy->getParamType(ParamIdx);

    if (NextTy->isIntegerTy(64) && ParamIdx + 1 < NumParams &&
        FTy->getParamType(ParamIdx + 1)->isIntegerTy(64)) {
      // Coerced: two consecutive i64 scalars carry TraceAddr / FnHandleAddr.
      Args.push_back(TraceC);
      Args.push_back(HandleC);
      ParamIdx += 2;
    } else if (NextTy->isPointerTy()) {
      // Byref: alloca a { i64, i64 } in the pointer's address space, store the
      // pair into it, and pass the alloca. Inlining the hook will fold the
      // load/store pair back into direct scalar uses.
      llvm::StructType *PairTy = llvm::StructType::get(I64Ty, I64Ty);
      unsigned AS =
          llvm::cast<llvm::PointerType>(NextTy)->getAddressSpace();
      llvm::AllocaInst *Slot =
          Builder.CreateAlloca(PairTy, AS, /*ArraySize=*/nullptr,
                                "luthier.te.byref");
      Slot->setAlignment(llvm::Align(8));
      Builder.CreateAlignedStore(
          llvm::ConstantStruct::get(PairTy, {TraceC, HandleC}), Slot,
          llvm::Align(8));
      Args.push_back(Slot);
      ParamIdx += 1;
    } else if (auto *PairTy = llvm::dyn_cast<llvm::StructType>(NextTy)) {
      // Legacy direct-struct path: some future Clang / another target may keep
      // the aggregate as a StructType param. Emit a ConstantStruct as before.
      Args.push_back(llvm::ConstantStruct::get(PairTy, {TraceC, HandleC}));
      ParamIdx += 1;
    } else {
      llvm_unreachable(
          "unexpected hook parameter lowering for EntryPointTraceFunctionEntry");
    }
  }
  return Args;
}


LUTHIER_DEFINE_TOOL_OFFLOAD_PARSER_HANDLES(
    luthier::PatchPCUsagesPass::Parser)

//===----------------------------------------------------------------------===//
// Pass driver
//===----------------------------------------------------------------------===//

PatchPCUsagesPass::PatchPCUsagesPass(TargetAddressHostResolverFn TargetAddressHostResolver,
                                                   llvm::Error &Err)
    : TargetAddressHostResolver(TargetAddressHostResolver),
      OffloadParser(std::make_unique<Parser>(Err)) {}

namespace {

/// \brief Keeps the lifted IR of one target trace function (owned by the
/// pinned \c TraceFunctionTranslationAnalysis ) in step with the PC-usage
/// rewrites by editing it in place, so the function never has to be
/// re-translated.
///
/// The translator stamps every IR instruction it emits for an MI with that
/// MI's distinct \c !pcsections node, and every MI a rewrite emits in place
/// of a trace MI inherits that MI's node. The node therefore keys the mapping
/// between an MI (or the group of MIs replacing it) and the IR instructions
/// modelling it. The \c PATCHPOINT marker of an injected payload carries its
/// own node, which is stamped on the \c luthier.patchpoint call emitted for
/// it, exactly as the translator would.
///
/// Each edit reproduces what translating the rewritten MIR would emit:
/// - an \c S_GETPC_B64 (or the return-address half of \c S_SWAPPC_B64 /
///   \c S_CALL_B64 ) rewritten into \c S_MOV_B32 immediates: the
///   \c llvm.amdgcn.s.getpc read becomes the constant it evaluates to;
/// - a jump retargeted through a scavenged pair behind a payload: a
///   \c luthier.patchpoint call is emitted before the lifted tail call, its
///   register defs are written into the register state the call passes, and
///   the call is re-emitted as an indirect tail call through the pair;
/// - a call lowered into a barrier jump: the block's fall-through edge is
///   replaced with \c unreachable , and blocks that only it reached (the
///   dropped synthetic \c S_ENDPGM continuation and its EXEC scaffolding)
///   are deleted.
class TraceFunctionIRPatcher {
public:
  explicit TraceFunctionIRPatcher(llvm::MachineFunction &MF)
      : MF(MF), F(MF.getFunction()),
        TRI(*MF.getSubtarget().getRegisterInfo()) {}

  /// \returns true if the function has lifted IR to keep up to date
  [[nodiscard]] bool isTranslated() const { return !F.empty(); }

  /// \returns true if the lifted IR was changed
  [[nodiscard]] bool isMutated() const { return Mutated; }

  [[nodiscard]] llvm::Function &getFunction() const { return F; }

  /// Replaces every \c llvm.amdgcn.s.getpc read lifted from the MI(s) tagged
  /// with \p MD by the constant \p PCValue the rewrite now materializes
  void replacePCRead(const llvm::MDNode *MD, std::uint64_t PCValue);

  /// Brings the IR in line with \p NewJump , the \c S_SETPC_B64(_return)
  /// that jumps through \p TargetPair right after \p PatchPoint , the marker
  /// of the payload writing the translated target into \p TargetPair .
  /// \p ErasedBodyBBs are the IR blocks of MBBs the rewrite erased
  llvm::Error rewriteTailCall(llvm::MachineInstr &NewJump,
                              const llvm::MachineInstr &PatchPoint,
                              llvm::MCRegister TargetPair,
                              llvm::ArrayRef<llvm::BasicBlock *> ErasedBodyBBs);

  /// Writes the register defs of the emitted patchpoints into the
  /// function's \c luthier.bb_exit_reg_map . Call once, after the last edit
  void finalize();

private:
  using IRBuilderTy =
      llvm::IRBuilder<llvm::ConstantFolder, llvm::IRBuilderCallbackInserter>;

  /// \returns an inserter that stamps \p MD on, and indexes, every
  /// instruction a builder creates
  llvm::IRBuilderCallbackInserter makeInserter(llvm::MDNode *MD) {
    return llvm::IRBuilderCallbackInserter{[this, MD](llvm::Instruction *I) {
      I->setMetadata(llvm::LLVMContext::MD_pcsections, MD);
      if (IndexValid)
        IRByMD[MD].push_back(I);
    }};
  }

  /// \returns the IR instructions currently tagged with \p MD
  llvm::ArrayRef<llvm::Instruction *> lookup(const llvm::MDNode *MD) {
    if (!IndexValid) {
      IRByMD.clear();
      for (llvm::Instruction &I : llvm::instructions(F))
        if (llvm::MDNode *PCS =
                I.getMetadata(llvm::LLVMContext::MD_pcsections))
          IRByMD[PCS].push_back(&I);
      IndexValid = true;
    }
    auto It = IRByMD.find(MD);
    if (It == IRByMD.end())
      return {};
    return It->second;
  }

  /// Erases \p I and drops it from the index
  void eraseInst(llvm::Instruction *I) {
    if (IndexValid)
      if (llvm::MDNode *PCS = I->getMetadata(llvm::LLVMContext::MD_pcsections))
        if (auto It = IRByMD.find(PCS); It != IRByMD.end())
          llvm::erase(It->second, I);
    I->eraseFromParent();
  }

  /// Lazily created translator, only used to query the argument layout of
  /// trace function calls; never translates anything
  llvm::Expected<const TraceFunctionTranslator &> getLayout() {
    if (!Layout) {
      llvm::Error Err = llvm::Error::success();
      auto T = std::make_unique<TraceFunctionTranslator>(MF, Err);
      LUTHIER_RETURN_ON_ERROR(std::move(Err));
      Layout = std::move(T);
    }
    return *Layout;
  }

  /// \returns where \p Reg is passed by a lifted tail call with
  /// \p NumCallArgs arguments, or \c std::nullopt if \p Reg lies outside
  /// the function's declared register file (a register scavenged past it,
  /// which the translation does not model); an error if it cannot be located
  llvm::Expected<std::optional<TraceFunctionTranslator::StandardCallArgSlot>>
  getSlot(llvm::MCRegister Reg, unsigned NumCallArgs);

  unsigned getRegSizeInBits(llvm::MCRegister Reg) const {
    return TRI.getRegSizeInBits(*TRI.getMinimalPhysRegClass(Reg));
  }

  std::string getDescName(const RegValueDesc &D) const {
    return formatRegValueDescName(D, TRI.getName(D.BaseReg));
  }

  /// Merges \p Lanes (32-bit values, lowest register first) into one integer
  static llvm::Value *composeLanes(llvm::IRBuilderBase &B,
                                   llvm::ArrayRef<llvm::Value *> Lanes);

  /// Splits the integer \p V into \p N 32-bit lanes, lowest register first
  static void splitLanes(llvm::IRBuilderBase &B, llvm::Value *V, unsigned N,
                         llvm::SmallVectorImpl<llvm::Value *> &Lanes);

  /// Turns \p BB 's terminator into \c unreachable and deletes the blocks
  /// that were only reachable through it
  void dropFallThrough(llvm::BasicBlock &BB,
                       llvm::ArrayRef<llvm::BasicBlock *> ErasedBodyBBs);

  llvm::MachineFunction &MF;
  llvm::Function &F;
  const llvm::TargetRegisterInfo &TRI;
  std::unique_ptr<TraceFunctionTranslator> Layout;
  llvm::DenseMap<const llvm::MDNode *, llvm::SmallVector<llvm::Instruction *, 4>>
      IRByMD;
  bool IndexValid{false};
  bool Mutated{false};
  /// Register values each block's patchpoints leave behind at its exit
  llvm::MapVector<const llvm::BasicBlock *,
                  llvm::SmallVector<std::pair<RegValueDesc, llvm::Value *>, 4>>
      ExitDefs;
};

void TraceFunctionIRPatcher::replacePCRead(const llvm::MDNode *MD,
                                           std::uint64_t PCValue) {
  if (!isTranslated() || !MD)
    return;
  llvm::SmallVector<llvm::IntrinsicInst *, 1> Reads;
  for (llvm::Instruction *I : lookup(MD))
    if (auto *II = llvm::dyn_cast<llvm::IntrinsicInst>(I);
        II && II->getIntrinsicID() == llvm::Intrinsic::amdgcn_s_getpc)
      Reads.push_back(II);
  for (llvm::IntrinsicInst *Read : Reads) {
    auto *C = llvm::ConstantInt::get(Read->getType(), PCValue);
    // The translator records a register written with a non-instruction value
    // in the function's entry register map instead of on an instruction.
    llvm::SmallVector<RegValueDesc, 2> Descs;
    getRegValues(*Read, Descs);
    for (const RegValueDesc &D : Descs)
      addEntryRegMapping(F, C, D, getDescName(D));
    Read->replaceAllUsesWith(C);
    eraseInst(Read);
    Mutated = true;
  }
}

llvm::Expected<std::optional<TraceFunctionTranslator::StandardCallArgSlot>>
TraceFunctionIRPatcher::getSlot(llvm::MCRegister Reg, unsigned NumCallArgs) {
  auto LayoutOrErr = getLayout();
  LUTHIER_RETURN_ON_ERROR(LayoutOrErr.takeError());
  if (LayoutOrErr->isOutsideRegFileAllocation(Reg))
    return std::nullopt;
  auto Slot = LayoutOrErr->getStandardCallArgSlot(Reg);
  if (!Slot || Slot->FirstArg + Slot->NumArgs > NumCallArgs)
    return LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
        "PatchPCUsagesPass: register {0} is not passed by the lifted tail "
        "calls of '{1}', so its value cannot be updated in the translation.",
        TRI.getName(Reg), F.getName()));
  return *Slot;
}

llvm::Value *
TraceFunctionIRPatcher::composeLanes(llvm::IRBuilderBase &B,
                                     llvm::ArrayRef<llvm::Value *> Lanes) {
  if (Lanes.size() == 1)
    return Lanes.front();
  auto *VecTy = llvm::FixedVectorType::get(B.getInt32Ty(), Lanes.size());
  llvm::Value *Vec = llvm::PoisonValue::get(VecTy);
  for (auto [Idx, Lane] : llvm::enumerate(Lanes))
    Vec = B.CreateInsertElement(Vec, Lane, B.getInt32(Idx));
  return B.CreateBitCast(Vec, B.getIntNTy(32 * Lanes.size()));
}

void TraceFunctionIRPatcher::splitLanes(
    llvm::IRBuilderBase &B, llvm::Value *V, unsigned N,
    llvm::SmallVectorImpl<llvm::Value *> &Lanes) {
  if (N == 1) {
    Lanes.push_back(V);
    return;
  }
  llvm::Value *Vec =
      B.CreateBitCast(V, llvm::FixedVectorType::get(B.getInt32Ty(), N));
  for (unsigned Idx = 0; Idx < N; ++Idx)
    Lanes.push_back(B.CreateExtractElement(Vec, B.getInt32(Idx)));
}

llvm::Error TraceFunctionIRPatcher::rewriteTailCall(
    llvm::MachineInstr &NewJump, const llvm::MachineInstr &PatchPoint,
    llvm::MCRegister TargetPair,
    llvm::ArrayRef<llvm::BasicBlock *> ErasedBodyBBs) {
  if (!isTranslated())
    return llvm::Error::success();
  llvm::MDNode *JumpMD = NewJump.getPCSections();
  llvm::MDNode *PPMD = PatchPoint.getPCSections();
  llvm::MachineBasicBlock &MBB = *NewJump.getParent();
  auto *BB = const_cast<llvm::BasicBlock *>(MBB.getBasicBlock());
  if (!JumpMD || !PPMD || !BB)
    return LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
        "PatchPCUsagesPass: MBB {0} of '{1}' has no translation or untagged "
        "instructions; cannot patch its lifted IR.",
        MBB.getNumber(), F.getName()));

  // 1. Locate the tail call lifted from the jump being replaced.
  llvm::CallInst *OldCall = nullptr;
  for (llvm::Instruction *I : lookup(JumpMD)) {
    auto *CI = llvm::dyn_cast<llvm::CallInst>(I);
    if (!CI || !CI->isTailCall() || CI->getParent() != BB)
      continue;
    if (const llvm::Function *Callee = CI->getCalledFunction();
        Callee && Callee->isIntrinsic())
      continue;
    OldCall = CI;
  }
  if (!OldCall)
    return LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
        "PatchPCUsagesPass: could not find the lifted tail call of the jump "
        "in MBB {0} of '{1}'.",
        MBB.getNumber(), F.getName()));

  // The call passes the complete register state as it stands at the jump,
  // one 32-bit lane per argument. Nothing sits between the PATCHPOINT and
  // the jump, so it is also the state the payload starts from.
  llvm::SmallVector<llvm::Value *> Args(OldCall->args());
  const unsigned NumArgs = Args.size();
  for (llvm::Value *A : Args)
    if (!A->getType()->isIntegerTy(32))
      return LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
          "PatchPCUsagesPass: lifted tail call in '{0}' does not pass the "
          "register state as 32-bit lanes.",
          F.getName()));

  // Registers past the declared register file (typically the scavenged
  // target pair) are not part of the passed state. Like the translator, the
  // IR drops writes to them from that state, but the values the payload
  // writes there are kept so the jump through them stays precise. Reading
  // one before it is written yields an unknown value: the scavenger only
  // hands out dead registers.
  llvm::SmallDenseMap<unsigned, llvm::Value *, 4> UnallocatedDefs;

  // 2. Emit the payload's \c luthier.patchpoint call, mirroring how the
  //    translator raises a PATCHPOINT: {payload handle, use values...} in,
  //    the def values out (void / the value / a literal struct of values).
  {
    IRBuilderTy B(F.getContext(), llvm::ConstantFolder{}, makeInserter(PPMD));
    B.SetInsertPoint(OldCall);
    auto *PayloadHandle = llvm::cast<llvm::Function>(
        const_cast<llvm::GlobalValue *>(PatchPoint.getOperand(2).getGlobal()));
    llvm::SmallVector<llvm::Value *, 4> PPArgs{PayloadHandle};
    llvm::SmallVector<llvm::Type *, 4> PPArgTys{PayloadHandle->getType()};
    llvm::SmallVector<
        std::pair<llvm::MCRegister,
                  std::optional<TraceFunctionTranslator::StandardCallArgSlot>>,
        4>
        DefSlots;
    for (const llvm::MachineOperand &Op : PatchPoint.operands()) {
      if (!Op.isReg())
        continue;
      const llvm::MCRegister Reg = Op.getReg().asMCReg();
      auto SlotOrErr = getSlot(Reg, NumArgs);
      LUTHIER_RETURN_ON_ERROR(SlotOrErr.takeError());
      if (Op.isDef()) {
        DefSlots.emplace_back(Reg, *SlotOrErr);
        continue;
      }
      llvm::Value *Use =
          *SlotOrErr ? composeLanes(B, llvm::ArrayRef(Args).slice(
                                           (*SlotOrErr)->FirstArg,
                                           (*SlotOrErr)->NumArgs))
                     : B.CreateFreeze(llvm::PoisonValue::get(
                           B.getIntNTy(getRegSizeInBits(Reg))));
      PPArgs.push_back(Use);
      PPArgTys.push_back(Use->getType());
    }

    llvm::SmallVector<llvm::Type *, 4> DefTys;
    for (const auto &[Reg, S] : DefSlots)
      DefTys.push_back(B.getIntNTy(getRegSizeInBits(Reg)));
    llvm::Type *RetTy = DefTys.empty()       ? B.getVoidTy()
                        : DefTys.size() == 1 ? DefTys.front()
                                             : llvm::StructType::get(
                                                   F.getContext(), DefTys);
    auto *PPFn = llvm::Function::Create(
        llvm::FunctionType::get(RetTy, PPArgTys, /*isVarArg=*/false),
        llvm::GlobalValue::ExternalLinkage, "luthier.patchpoint",
        F.getParent());
    llvm::CallInst *PPCall = B.CreateCall(PPFn, PPArgs);

    // Write the defs into the register state the jump passes on.
    auto &BBExitDefs = ExitDefs[BB];
    for (auto [Idx, RegAndSlot] : llvm::enumerate(DefSlots)) {
      auto &[Reg, OptSlot] = RegAndSlot;
      llvm::Value *Def =
          DefSlots.size() == 1
              ? PPCall
              : B.CreateExtractValue(PPCall, {static_cast<unsigned>(Idx)});
      if (!OptSlot) {
        UnallocatedDefs[Reg.id()] = Def;
        continue;
      }
      const auto &S = *OptSlot;
      if (auto *DefI = llvm::dyn_cast<llvm::Instruction>(Def))
        attachRegValue(*DefI, S.Desc, getDescName(S.Desc));
      llvm::SmallVector<llvm::Value *, 2> Lanes;
      splitLanes(B, Def, S.NumArgs, Lanes);
      llvm::copy(Lanes, Args.begin() + S.FirstArg);
      llvm::erase_if(BBExitDefs, [&](const auto &E) {
        return E.first.BaseReg == S.Desc.BaseReg &&
               E.first.HalfWordOffset < S.Desc.HalfWordOffset +
                                            S.Desc.NumHalves &&
               S.Desc.HalfWordOffset <
                   E.first.HalfWordOffset + E.first.NumHalves;
      });
      BBExitDefs.emplace_back(S.Desc, Def);
    }
  }

  // 3. Re-emit the jump as an indirect tail call through the target pair.
  llvm::CallInst *NewCall;
  {
    auto SlotOrErr = getSlot(TargetPair, NumArgs);
    LUTHIER_RETURN_ON_ERROR(SlotOrErr.takeError());
    IRBuilderTy B(F.getContext(), llvm::ConstantFolder{},
                  makeInserter(JumpMD));
    B.SetInsertPoint(OldCall);
    llvm::Value *Target = nullptr;
    if (*SlotOrErr) {
      Target = composeLanes(B, llvm::ArrayRef(Args).slice(
                                   (*SlotOrErr)->FirstArg,
                                   (*SlotOrErr)->NumArgs));
    } else if (llvm::Value *Def = UnallocatedDefs.lookup(TargetPair.id())) {
      Target = Def;
    } else {
      // The payload may have written the pair one half at a time.
      llvm::Value *Lo = UnallocatedDefs.lookup(
          TRI.getSubReg(TargetPair, llvm::AMDGPU::sub0).id());
      llvm::Value *Hi = UnallocatedDefs.lookup(
          TRI.getSubReg(TargetPair, llvm::AMDGPU::sub1).id());
      Target = Lo && Hi ? composeLanes(B, {Lo, Hi})
                        : B.CreateFreeze(llvm::PoisonValue::get(
                              B.getIntNTy(getRegSizeInBits(TargetPair))));
    }
    llvm::Value *FuncPtr = B.CreateBitOrPointerCast(Target, B.getPtrTy());
    NewCall = B.CreateCall(OldCall->getFunctionType(), FuncPtr, Args);
    NewCall->setTailCallKind(llvm::CallInst::TCK_Tail);
    NewCall->setCallingConv(OldCall->getCallingConv());
  }
  OldCall->replaceAllUsesWith(NewCall);
  eraseInst(OldCall);

  // 4. Drop what only fed the old call (e.g. the S_ADD_PC_I64 target
  //    arithmetic, or a direct callee's displacement math).
  for (bool Changed = true; Changed;) {
    Changed = false;
    llvm::SmallVector<llvm::Instruction *, 8> Group(lookup(JumpMD));
    for (llvm::Instruction *I : Group)
      if (I != NewCall && I->use_empty() &&
          llvm::wouldInstructionBeTriviallyDead(I)) {
        eraseInst(I);
        Changed = true;
      }
  }

  // 5. The jump is a barrier: the block no longer falls through.
  if (!MBB.canFallThrough())
    dropFallThrough(*BB, ErasedBodyBBs);

  Mutated = true;
  return llvm::Error::success();
}

void TraceFunctionIRPatcher::dropFallThrough(
    llvm::BasicBlock &BB, llvm::ArrayRef<llvm::BasicBlock *> ErasedBodyBBs) {
  llvm::Instruction *Term = BB.getTerminator();
  if (!Term || llvm::isa<llvm::UnreachableInst>(Term))
    return;
  llvm::SmallSetVector<llvm::BasicBlock *, 4> OldSuccs;
  for (llvm::BasicBlock *Succ : llvm::successors(&BB))
    OldSuccs.insert(Succ);
  for (llvm::BasicBlock *Succ : OldSuccs)
    Succ->removePredecessor(&BB);
  eraseInst(Term);
  llvm::IRBuilder<>(&BB).CreateUnreachable();
  // \c removePredecessor may have folded tagged PHIs away
  IndexValid = false;

  // A block is dead once nothing reaches it, unless it is the IR block of a
  // live MBB (those may legitimately have no IR predecessor) or the entry.
  llvm::SmallPtrSet<const llvm::BasicBlock *, 16> LiveBodies;
  for (const llvm::MachineBasicBlock &LiveMBB : MF)
    if (const llvm::BasicBlock *Body = LiveMBB.getBasicBlock())
      LiveBodies.insert(Body);
  llvm::SmallSetVector<llvm::BasicBlock *, 8> Dead;
  llvm::SmallVector<llvm::BasicBlock *, 8> Worklist(OldSuccs.begin(),
                                                    OldSuccs.end());
  Worklist.append(ErasedBodyBBs.begin(), ErasedBodyBBs.end());
  while (!Worklist.empty()) {
    llvm::BasicBlock *Cand = Worklist.pop_back_val();
    if (Cand == &F.getEntryBlock() || LiveBodies.contains(Cand) ||
        Dead.contains(Cand))
      continue;
    if (!llvm::all_of(llvm::predecessors(Cand), [&](llvm::BasicBlock *Pred) {
          return Dead.contains(Pred);
        }))
      continue;
    Dead.insert(Cand);
    llvm::append_range(Worklist, llvm::successors(Cand));
  }
  if (!Dead.empty())
    llvm::DeleteDeadBlocks(Dead.takeVector());
}

void TraceFunctionIRPatcher::finalize() {
  // Only blocks ending in a patched tail call have new exit values; such a
  // block has no IR successor, so its entry is informational. Slices a
  // payload overwrote are replaced by its defs; entries of deleted blocks
  // drop out because their block address no longer resolves.
  if (ExitDefs.empty() || !F.getMetadata(BBExitRegMapMDKindName))
    return;
  llvm::DenseMap<const llvm::BasicBlock *,
                 llvm::SmallVector<std::pair<RegValueDesc, llvm::Value *>, 8>>
      ExitMap;
  getBBExitRegMap(F, ExitMap);

  llvm::SmallVector<llvm::MDNode *, 16> PerBBEntries;
  for (llvm::BasicBlock &BB : F) {
    auto It = ExitMap.find(&BB);
    if (It == ExitMap.end())
      continue;
    auto &Slices = It->second;
    if (auto DefIt = ExitDefs.find(&BB); DefIt != ExitDefs.end()) {
      for (const auto &[DefDesc, DefV] : DefIt->second) {
        llvm::erase_if(Slices, [&](const auto &S) {
          return S.first.BaseReg == DefDesc.BaseReg &&
                 S.first.HalfWordOffset <
                     DefDesc.HalfWordOffset + DefDesc.NumHalves &&
                 DefDesc.HalfWordOffset <
                     S.first.HalfWordOffset + S.first.NumHalves;
        });
        Slices.emplace_back(DefDesc, DefV);
      }
    }
    // \c BBExitRegSlice holds views into \c Names : reserve so they stay put
    llvm::SmallVector<std::string, 8> Names;
    llvm::SmallVector<BBExitRegSlice, 8> Entry;
    Names.reserve(Slices.size());
    Entry.reserve(Slices.size());
    for (const auto &[Desc, V] : Slices) {
      Names.push_back(getDescName(Desc));
      Entry.push_back({V, Desc, llvm::StringRef(Names.back())});
    }
    PerBBEntries.push_back(buildBBExitRegMapEntry(F, &BB, Entry));
  }
  setBBExitRegMap(F, PerBBEntries);
}

/// Container for the pass's per-run state. Kept local so the pass itself is
/// stateless outside its members.
struct RunContext {
  Prototype &P;
  PrototypeAnalysisManager &PAM;
  llvm::FunctionAnalysisManager &IFAM;
  llvm::Module &IModule;
  llvm::LLVMContext &Ctx;
  const PrototypeCallGraph &CG;
  // IPPredCFG + IPPredicatedLiveness reached directly by the scavenger:
  // no MBB-livein seeding step, live-outs are read straight off the
  // successor PMBBs.
  const IPPredicatedCFG &IPCFG;
  const IPPredicatedLiveness &IPLiveness;
  llvm::DenseMap<std::uint64_t, SiteResolution> ByTraceAddr;
  PatchPCUsagesPass::TargetAddressHostResolverFn TargetAddressHostResolver;
  std::uint64_t HostFnPtr;
  unsigned SiteIdx{0};

  // Resolve the shadow host handles the pass exposes once per run.
  llvm::Function *PatchRegSingleFn{nullptr};
  // One resolved specialization of \c PatchRegMultiHook<N>::hook per
  // candidate count; index (N-1). Any entry left null renders that
  // specialization unavailable — the fallback path below skips it.
  llvm::Function *PatchRegMultiHookByN[MaxMultiHookN] = {nullptr};

  // In-place editors of the lifted IR of every target function a rewrite
  // touched; see \c TraceFunctionIRPatcher . Direct-initialized to a
  // zero-reserved \c MapVector so aggregate initialization of \c RunContext
  // doesn't have to name the field.
  llvm::MapVector<llvm::MachineFunction *,
                  std::unique_ptr<TraceFunctionIRPatcher>>
      IRPatchers{};

  TraceFunctionIRPatcher &getIRPatcher(llvm::MachineFunction &MF) {
    std::unique_ptr<TraceFunctionIRPatcher> &Patcher = IRPatchers[&MF];
    if (!Patcher)
      Patcher = std::make_unique<TraceFunctionIRPatcher>(MF);
    return *Patcher;
  }
};

/// Small local helper: `siteResolution` on a callgraph miss returns an
/// empty, "incomplete" record, matching the semantics of a site the
/// analysis did not touch at all.
SiteResolution
resolveSiteAtAddr(const RunContext &RC, std::optional<std::uint64_t> Addr) {
  if (!Addr)
    return SiteResolution{};
  auto It = RC.ByTraceAddr.find(*Addr);
  if (It == RC.ByTraceAddr.end())
    return SiteResolution{};
  return It->second;
}

/// Inject the appropriate hook at \p MI that translates the app-domain jump
/// target held in \p SrcReg into its trace-function handle and writes it to
/// \p DstReg : either
/// \c patchRegSingle (fully-resolved single target) or an explicit
/// specialization of \c PatchRegMultiHook<N>::hook for N ∈ [1..5]. Extra
/// codegen-time candidates beyond \c MaxMultiHookN are dropped from the
/// compile-time check; the specialization's own runtime EntryPointToTraceFunctionAddrMap +
/// hostcall path still resolves those addresses if they arise.
///
/// Both payloads are created in \c PayloadLaneMode::SingleLane . Everything
/// these hooks do is wave-uniform — they compute one function handle and write
/// it into a scalar register — while the fallback's spinlock and hostcall are
/// actively wrong to run per-lane (duplicate host callbacks) and cannot be
/// made single-lane with a \c __lane_id() guard, because structurizing the
/// guarded CAS loop masks the winning lane out of EXEC before it can release
/// the lock.
llvm::Error injectRegPatchPayload(RunContext &RC, llvm::MachineInstr &MI,
                                  llvm::MCRegister SrcReg,
                                  llvm::MCRegister DstReg,
                                  const SiteResolution &SR) {
  // Fast path: exactly one target and the site is fully resolved. This maps
  // to the direct write in `patchRegSingle`, no fallback needed.
  if (SR.Targets.size() == 1 && !SR.IsIncomplete) {
    auto Args = buildSingleArgs(RC.IModule, DstReg, SR.Targets.front());
    return RC.P
        .createInjectedPayload(*RC.PatchRegSingleFn, MI, RC.IFAM, Args,
                               luthier::PayloadLaneMode::SingleLane)
        .takeError();
  }

  // Multi / incomplete: collect at most \c MaxMultiHookN codegen-time
  // candidates. Recover each candidate's trace address by reading the entry
  // instruction's \c MD_pcsections; candidates with no trace address are
  // skipped since we couldn't match them at runtime anyway (the fallback
  // EntryPointToTraceFunctionAddrMap + hostcall still handles them).
  llvm::SmallVector<llvm::Function *, MaxMultiHookN> Targets;
  llvm::SmallVector<std::uint64_t, MaxMultiHookN> TraceAddrs;
  for (llvm::Function *F : SR.Targets) {
    if (Targets.size() == MaxMultiHookN)
      break;
    if (!F || F->empty())
      continue;
    auto Addr = getIRTraceAddr(&F->getEntryBlock().front());
    if (!Addr)
      continue;
    Targets.push_back(F);
    TraceAddrs.push_back(*Addr);
  }

  // Zero-candidate case: fall back to the smallest specialization (N=1)
  // with a bogus (0,0) pair so the compile-time check is guaranteed to
  // miss and control drops straight into the EntryPointToTraceFunctionAddrMap + hostcall
  // fallback. Keeps the dispatch table dense.
  if (Targets.empty()) {
    Targets.push_back(nullptr);
    TraceAddrs.push_back(0);
  }

  const unsigned N = static_cast<unsigned>(Targets.size());
  assert(N >= 1 && N <= MaxMultiHookN &&
         "PatchRegMultiHook candidate count out of the supported range");
  llvm::Function *Hook = RC.PatchRegMultiHookByN[N - 1];
  if (!Hook)
    return LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
        "PatchPCUsagesPass: PatchRegMultiHook<{0}>::hook shadow "
        "handle was not resolved — the pass's device fat binary is missing "
        "this specialization.",
        N));

  // The zero-candidate stand-in for N=1 sends `nullptr` as the Function*;
  // the args builder maps that to a `0`-valued `FnHandleAddr` field — a
  // guaranteed mismatch against every legitimate runtime trace address.
  //
  // Drive the payload build directly (rather than through the ArrayRef<Value*>
  // overload) so \c buildMultiHookArgs can insert allocas for byref-lowered
  // EntryPointTraceFunctionEntry parameters through the payload's builder.
  return RC.P
      .createInjectedPayload(
          MI, RC.IFAM,
          [&](llvm::IRBuilderBase &Builder) -> llvm::Error {
            llvm::SmallVector<llvm::Value *, 8> HookArgs = buildMultiHookArgs(
                RC.IModule, *Hook, SrcReg, DstReg, Targets, TraceAddrs,
                RC.HostFnPtr,
                Builder);
            llvm::CallInst *HookCall = Builder.CreateCall(Hook, HookArgs);
            llvm::InlineFunctionInfo IFI;
            llvm::InlineResult IR = llvm::InlineFunction(*HookCall, IFI);
            if (!IR.isSuccess())
              return LUTHIER_MAKE_GENERIC_ERROR(
                  "Failed to force-inline hook '" + Hook->getName().str() +
                  "' into payload: " + IR.getFailureReason());
            return llvm::Error::success();
          },
          luthier::PayloadLaneMode::SingleLane)
      .takeError();
}

/// Rewrite a single S_GETPC_B64 into a pair of S_MOV_B32 immediates
/// materializing `TraceAddr + 4` into its destination pair. In the lifted
/// IR, the PC read becomes that constant.
void rewriteGetPC(RunContext &RC, llvm::MachineInstr &MI,
                  std::uint64_t TraceAddr) {
  llvm::MachineBasicBlock &MBB = *MI.getParent();
  llvm::MachineFunction &MF = *MI.getMF();
  const auto &TII = *MF.getSubtarget().getInstrInfo();
  const auto &TRI = *MF.getSubtarget().getRegisterInfo();
  const llvm::MCRegister DstPair = MI.getOperand(0).getReg();
  emitMaterialize64BitImm(MBB, MI, DstPair, TraceAddr + 4, TII, TRI);
  RC.getIRPatcher(MF).replacePCRead(MI.getPCSections(), TraceAddr + 4);
  MI.eraseFromParent();
}

/// \returns the PATCHPOINT marker \c Prototype::createInjectedPayload just
/// inserted right before \p MI
llvm::Expected<llvm::MachineInstr &>
getInjectedPatchPoint(llvm::MachineInstr &MI) {
  llvm::MachineBasicBlock &MBB = *MI.getParent();
  if (MI.getIterator() == MBB.begin() ||
      std::prev(MI.getIterator())->getOpcode() !=
          llvm::TargetOpcode::PATCHPOINT)
    return LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
        "PatchPCUsagesPass: no PATCHPOINT marker precedes the patched jump in "
        "MF '{0}' MBB {1}",
        MI.getMF()->getName(), MBB.getNumber()));
  return *std::prev(MI.getIterator());
}

/// S_SETPC_B64: scavenge an SReg_64 pair, inject a payload that translates
/// operand-0's app-domain target into the scavenged pair, and retarget the
/// jump at the scavenged pair.
///
/// The app's target register is left untouched on purpose: the app may keep
/// it live past the jump (e.g. a callee address the compiler reuses for a
/// later call). Writing the instrumented handle back into it would hand that
/// later jump an instrumented address, which the runtime resolver cannot
/// match and the host would then try to lift as app code.
llvm::Error rewriteSetPC(RunContext &RC, llvm::MachineInstr &MI) {
  const auto &MF = *MI.getMF();
  llvm::MachineOperand &TargetMO = MI.getOperand(0);
  const llvm::MCRegister TargetReg = TargetMO.getReg().asMCReg();

  llvm::MCRegister ScavPair =
      scavengeSReg64PairAt(MI, RC.IPCFG, RC.IPLiveness, {TargetReg});
  if (!ScavPair)
    return LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
        "PatchPCUsagesPass: could not scavenge SReg_64 for S_SETPC_B64 "
        "target in MF '{0}' MBB {1}",
        MF.getName(), MI.getParent()->getNumber()));

  auto SR = resolveSiteAtAddr(RC, getMITraceAddr(MI));
  if (auto Err = injectRegPatchPayload(RC, MI, TargetReg, ScavPair, SR))
    return Err;
  auto PatchPointOrErr = getInjectedPatchPoint(MI);
  LUTHIER_RETURN_ON_ERROR(PatchPointOrErr.takeError());

  TargetMO.setReg(ScavPair);
  return RC.getIRPatcher(*MI.getMF())
      .rewriteTailCall(MI, *PatchPointOrErr, ScavPair, {});
}

/// Drop the synthetic \c S_ENDPGM continuation \c CodeDiscoveryPass placed
/// after \p CallMBB (which held the original call/branch MI). Once the
/// call MI has been lowered to \c S_SETPC_B64_return the continuation is
/// unreachable: the return is a barrier terminator, control never falls
/// through to it. Leaving the stale \c CallMBB → \c EndpgmMBB successor
/// edge would tell downstream liveness / IP-predicated-CFG consumers that
/// this MBB has an intra-procedural successor when it really has none —
/// so remove the edge here, and delete the dead MBB when nothing else
/// references it.
///
/// A synthetic-endpgm MBB is identified by its shape rather than a flag,
/// mirroring the "1 MI, opcode \c S_ENDPGM" pattern \c CodeDiscoveryPass
/// emits (see the "Isolated synthetic S_ENDPGM MBB" section).
///
/// \returns the lifted IR blocks of the erased MBBs, so the translation can
/// drop them as well
llvm::SmallVector<llvm::BasicBlock *, 2>
dropDeadSyntheticEndpgmContinuation(llvm::MachineBasicBlock &CallMBB) {
  llvm::SmallVector<llvm::BasicBlock *, 2> ErasedBodyBBs;
  llvm::SmallVector<llvm::MachineBasicBlock *, 2> DeadSuccs;
  for (llvm::MachineBasicBlock *Succ : CallMBB.successors()) {
    if (Succ->size() != 1)
      continue;
    if (Succ->back().getOpcode() != llvm::AMDGPU::S_ENDPGM)
      continue;
    DeadSuccs.push_back(Succ);
  }
  for (llvm::MachineBasicBlock *Succ : DeadSuccs) {
    CallMBB.removeSuccessor(Succ);
    if (Succ->pred_empty()) {
      if (const llvm::BasicBlock *BodyBB = Succ->getBasicBlock())
        ErasedBodyBBs.push_back(const_cast<llvm::BasicBlock *>(BodyBB));
      Succ->eraseFromParent();
      LLVM_DEBUG(llvm::dbgs() << "[PatchPCUsagesPass]     dropped dead "
                                 "synthetic S_ENDPGM MBB\n");
    }
  }
  return ErasedBodyBBs;
}

/// S_SWAPPC_B64: materialize `TraceAddr + 4` into the RA-dest pair via
/// direct S_MOV_B32s, inject the target-reg payload as above, and lower
/// the opcode from S_SWAPPC_B64 to S_SETPC_B64 so the atomic RA write
/// baked into S_SWAPPC_B64's semantics no longer overwrites our value.
llvm::Error rewriteSwapPC(RunContext &RC, llvm::MachineInstr &MI,
                          std::uint64_t TraceAddr) {
  llvm::MachineBasicBlock &MBB = *MI.getParent();
  const auto &MF = *MI.getMF();
  const auto &TII = *MF.getSubtarget().getInstrInfo();
  const auto &TRI = *MF.getSubtarget().getRegisterInfo();

  const llvm::MCRegister DstPair = MI.getOperand(0).getReg();
  const llvm::MCRegister TargetReg = MI.getOperand(1).getReg().asMCReg();

  // 0. Scavenge a pair for the translated target. It must not overlap the
  //    app's target register (read by the payload, and kept intact for the
  //    app — see rewriteSetPC) nor the return-address pair materialized
  //    below.
  llvm::MCRegister ScavPair = scavengeSReg64PairAt(
      MI, RC.IPCFG, RC.IPLiveness, {TargetReg, DstPair});
  if (!ScavPair)
    return LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
        "PatchPCUsagesPass: could not scavenge SReg_64 for S_SWAPPC_B64 "
        "target in MF '{0}' MBB {1}",
        MF.getName(), MBB.getNumber()));

  // 1. Manually pre-write the RA reg with the trace-domain return address;
  //    the lifted IR's PC read becomes that constant.
  emitMaterialize64BitImm(MBB, MI, DstPair, TraceAddr + 4, TII, TRI);
  RC.getIRPatcher(*MBB.getParent())
      .replacePCRead(MI.getPCSections(), TraceAddr + 4);

  // 2. Inject the target-reg payload — it translates TargetReg into the
  //    handle of the resolved trace Function, written to ScavPair, before
  //    the jump fires.
  auto SR = resolveSiteAtAddr(RC, TraceAddr);
  if (auto Err = injectRegPatchPayload(RC, MI, TargetReg, ScavPair, SR))
    return Err;
  auto PatchPointOrErr = getInjectedPatchPoint(MI);
  LUTHIER_RETURN_ON_ERROR(PatchPointOrErr.takeError());

  // 3. Convert S_SWAPPC_B64 into a plain S_SETPC_B64 through ScavPair: build
  //    a fresh MI, then drop the original.
  //    Copy the pcsections MDNode (\c TargetMachineInstrMDNode) across so
  //    downstream analyses still see the same trace address / relaxation
  //    flag / retranslation bit on the rewritten jump.
  const llvm::DebugLoc DL = MI.getDebugLoc();
  llvm::MDNode *TraceMD = MI.getPCSections();
  auto NewMI = llvm::BuildMI(MBB, MI, DL, TII.get(llvm::AMDGPU::S_SETPC_B64_return))
                   .addReg(ScavPair);
  if (TraceMD)
    NewMI->setPCSections(*MI.getMF(), TraceMD);
  MI.eraseFromParent();
  auto ErasedBodyBBs = dropDeadSyntheticEndpgmContinuation(MBB);
  return RC.getIRPatcher(*MBB.getParent())
      .rewriteTailCall(*NewMI, *PatchPointOrErr, ScavPair, ErasedBodyBBs);
}

/// S_CALL_B64: scavenge an SReg_64 pair to hold the jump target, materialize
/// the trace-domain RA (`TraceAddr + 4`) into operand-0's RA reg, inject the
/// callgraph-driven target-reg payload writing the scavenged pair, then
/// lower to `S_SETPC_B64 <scavenged>`.
llvm::Error rewriteCall(RunContext &RC, llvm::MachineInstr &MI,
                        std::uint64_t TraceAddr) {
  llvm::MachineBasicBlock &MBB = *MI.getParent();
  const auto &MF = *MI.getMF();
  const auto &TII = *MF.getSubtarget().getInstrInfo();
  const auto &TRI = *MF.getSubtarget().getRegisterInfo();

  llvm::MCRegister ScavPair =
      scavengeSReg64PairAt(MI, RC.IPCFG, RC.IPLiveness);
  if (!ScavPair)
    return LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
        "PatchPCUsagesPass: could not scavenge SReg_64 for S_CALL_B64 "
        "target in MF '{0}' MBB {1}",
        MF.getName(), MBB.getNumber()));

  // Materialize RA (dst operand of S_CALL_B64); the lifted IR's PC read
  // becomes that constant.
  const llvm::MCRegister DstPair = MI.getOperand(0).getReg();
  emitMaterialize64BitImm(MBB, MI, DstPair, TraceAddr + 4, TII, TRI);
  RC.getIRPatcher(*MBB.getParent())
      .replacePCRead(MI.getPCSections(), TraceAddr + 4);

  // Inject the callee-reg patch payload against the scavenged pair.
  auto SR = resolveSiteAtAddr(RC, TraceAddr);
  if (auto Err = injectRegPatchPayload(RC, MI, ScavPair, ScavPair, SR))
    return Err;
  auto PatchPointOrErr = getInjectedPatchPoint(MI);
  LUTHIER_RETURN_ON_ERROR(PatchPointOrErr.takeError());

  // Emit `S_SETPC_B64 <scavenged>` and carry the original S_CALL_B64's
  // pcsections MDNode across.
  const llvm::DebugLoc DL = MI.getDebugLoc();
  llvm::MDNode *TraceMD = MI.getPCSections();
  auto NewMI = llvm::BuildMI(MBB, MI, DL, TII.get(llvm::AMDGPU::S_SETPC_B64_return))
                   .addReg(ScavPair);
  if (TraceMD)
    NewMI->setPCSections(*MI.getMF(), TraceMD);
  MI.eraseFromParent();
  auto ErasedBodyBBs = dropDeadSyntheticEndpgmContinuation(MBB);
  return RC.getIRPatcher(*MBB.getParent())
      .rewriteTailCall(*NewMI, *PatchPointOrErr, ScavPair, ErasedBodyBBs);
}

/// S_ADD_PC_I64: as S_CALL_B64 but with no return address to materialize.
llvm::Error rewriteAddPC(RunContext &RC, llvm::MachineInstr &MI,
                        std::uint64_t TraceAddr) {
  llvm::MachineBasicBlock &MBB = *MI.getParent();
  const auto &MF = *MI.getMF();
  const auto &TII = *MF.getSubtarget().getInstrInfo();

  llvm::MCRegister ScavPair =
      scavengeSReg64PairAt(MI, RC.IPCFG, RC.IPLiveness);
  if (!ScavPair)
    return LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
        "PatchPCUsagesPass: could not scavenge SReg_64 for "
        "S_ADD_PC_I64 target in MF '{0}' MBB {1}",
        MF.getName(), MBB.getNumber()));

  auto SR = resolveSiteAtAddr(RC, TraceAddr);
  if (auto Err = injectRegPatchPayload(RC, MI, ScavPair, ScavPair, SR))
    return Err;
  auto PatchPointOrErr = getInjectedPatchPoint(MI);
  LUTHIER_RETURN_ON_ERROR(PatchPointOrErr.takeError());

  // Emit `S_SETPC_B64 <scavenged>` and carry the original S_ADD_PC_I64's
  // pcsections MDNode across.
  const llvm::DebugLoc DL = MI.getDebugLoc();
  llvm::MDNode *TraceMD = MI.getPCSections();
  auto NewMI = llvm::BuildMI(MBB, MI, DL, TII.get(llvm::AMDGPU::S_SETPC_B64_return))
                   .addReg(ScavPair);
  if (TraceMD)
    NewMI->setPCSections(*MI.getMF(), TraceMD);
  MI.eraseFromParent();
  auto ErasedBodyBBs = dropDeadSyntheticEndpgmContinuation(MBB);
  return RC.getIRPatcher(*MBB.getParent())
      .rewriteTailCall(*NewMI, *PatchPointOrErr, ScavPair, ErasedBodyBBs);
}

bool needsPCRewrite(const llvm::MachineInstr &MI) {
  if (!getMITraceAddr(MI))
    return false;
  switch (MI.getOpcode()) {
  case llvm::AMDGPU::S_GETPC_B64:
  case llvm::AMDGPU::S_SETPC_B64:
  case llvm::AMDGPU::S_SETPC_B64_return:
  case llvm::AMDGPU::S_SWAPPC_B64:
  case llvm::AMDGPU::S_CALL_B64:
  case llvm::AMDGPU::S_ADD_PC_I64:
    return true;
  default:
    return false;
  }
}

/// Dispatch on `MI`'s opcode. Returns `llvm::Error::success()` for
/// instructions the pass does not touch.
llvm::Error rewriteIfRelevant(RunContext &RC, llvm::MachineInstr &MI) {
  auto TraceAddr = getMITraceAddr(MI);
  if (!TraceAddr)
    return llvm::Error::success();

  // Every rewrite below keeps the lifted IR of the containing function in
  // step with the MIR it produces (see \c TraceFunctionIRPatcher ).
  const unsigned Opcode = MI.getOpcode();
  switch (Opcode) {
  case llvm::AMDGPU::S_GETPC_B64:
    rewriteGetPC(RC, MI, *TraceAddr);
    return llvm::Error::success();
  case llvm::AMDGPU::S_SETPC_B64:
  case llvm::AMDGPU::S_SETPC_B64_return:
    return rewriteSetPC(RC, MI);
  case llvm::AMDGPU::S_SWAPPC_B64:
    return rewriteSwapPC(RC, MI, *TraceAddr);
  case llvm::AMDGPU::S_CALL_B64:
    return rewriteCall(RC, MI, *TraceAddr);
  case llvm::AMDGPU::S_ADD_PC_I64:
    return rewriteAddPC(RC, MI, *TraceAddr);
  default:
    return llvm::Error::success();
  }
}

} // namespace

llvm::PreservedAnalyses
PatchPCUsagesPass::run(Prototype &P, PrototypeAnalysisManager &PAM) {
  llvm::Module &IModule = P.getInstrumentationModule();
  llvm::LLVMContext &Ctx = IModule.getContext();

  assert(OffloadParser && "Offload parser is nullptr");

  auto &TargetMAM =
      PAM.getResult<TargetModuleAnalysisManagerPrototypeProxy>(P).getManager();
  auto &IMAM =
      PAM.getResult<IModuleAnalysisManagerPrototypeProxy>(P).getManager();
  auto &EPRes = TargetMAM.getResult<InitialEntryPointAnalysis>(
      P.getTargetModule());
  const EntryPoint EP = EPRes.getInitialEntryPoint();


  auto EmitAndReturn = [&](llvm::Error Err, bool Mutated) {
    Ctx.emitError(llvm::toString(std::move(Err)));
    return Mutated ? llvm::PreservedAnalyses::none()
                   : llvm::PreservedAnalyses::all();
  };

  /// Collect every instruction that needs PC-usage rewriting
  llvm::SmallVector<llvm::MachineInstr *, 16> InstrsToRewrite;
  P.forEachTargetMF(PAM, [&](llvm::MachineFunction &MF) {
    for (llvm::MachineBasicBlock &MBB : MF) {
      for (llvm::MachineInstr &MI : MBB) {
        if (needsPCRewrite(MI))
          InstrsToRewrite.push_back(&MI);
      }
    }
  });

  /// A kernel with nothing to patch never reaches the runtime resolver, so
  /// return early. A device-function entry point cannot: its ctor is what
  /// publishes its (trace address -> instrumented handle) pair into the
  /// enclosing kernel's runtime table, and the runtime resolver loaded this
  /// object for exactly that. A device function with no PC usage of its own
  /// (e.g. a call's return site that is a lone \c s_endpgm ) still needs the
  /// seed and the ctor, so it falls through to emit them below.
  if (InstrsToRewrite.empty() && EP.isKernel())
    return llvm::PreservedAnalyses::all();

  /// Link the instrumentation logic with the IModule
  const llvm::TargetMachine &TM =
      IMAM.getResult<llvm::MachineModuleAnalysis>(IModule).getMMI().getTarget();
  std::string CPU(TM.getTargetCPU());
  llvm::SubtargetFeatures Features(TM.getTargetFeatureString());
  if (auto Err = OffloadParser->parseAndLinkIntoModule(CPU, Features, IModule))
    return EmitAndReturn(std::move(Err), /*Mutated=*/false);


  // Fetch the callgraph before the ctor/dtor decision — the kernel-entry
  // path can short-circuit the whole runtime resolver setup when every
  // edge is direct and the callgraph is fully recovered.
  const auto &CG = PAM.getResult<PrototypeCallGraphAnalysis>(P);

  if (auto Err = handleEntryPointToTraceFunctionAddrMapCtorDtor(
          P, EP, CG))
    return EmitAndReturn(std::move(Err), /*Mutated=*/true);

  // The analyses the IModule changes below would invalidate; the same set
  // whether or not any patch site was rewritten.
  auto MakeResultPA = []() {
    llvm::PreservedAnalyses PA = llvm::PreservedAnalyses::all();
    PA.abandon<InjectedPayloadAndInstPointAnalysis>();
    PA.abandon<PrototypeCallGraphAnalysis>();
    PA.abandon<IPPredicatedLivenessAnalysis>();
    PA.abandon<IPPredCFGAnalysis>();
    return PA;
  };

  // A device-function entry point with no PC usage only needed the seed and
  // ctor emitted above. Nothing will call the patch hooks, so unpin them from
  // the used lists the parser link put them in and let DCE drop them.
  if (InstrsToRewrite.empty()) {
    using TE = EntryPointTraceFunctionEntry;
    llvm::SmallPtrSet<llvm::Constant *, 8> UnusedHooks;
    auto CollectHook = [&](auto *HostHandle) {
      if (llvm::Function *F =
              OffloadParser->getLLVMHandle<llvm::Function>(IModule, HostHandle))
        UnusedHooks.insert(F);
    };
    CollectHook(&patchRegSingle);
    CollectHook(&patchRegMulti<TE>);
    CollectHook(&patchRegMulti<TE, TE>);
    CollectHook(&patchRegMulti<TE, TE, TE>);
    CollectHook(&patchRegMulti<TE, TE, TE, TE>);
    CollectHook(&patchRegMulti<TE, TE, TE, TE, TE>);
    llvm::removeFromUsedLists(IModule, [&](llvm::Constant *C) {
      return C && UnusedHooks.contains(C->stripPointerCasts());
    });
    return MakeResultPA();
  }

  // Inter-procedural predicated liveness. The scavenger reads live-outs
  // straight off each MI's PMBB successors — no per-MBB livein-seeding
  // step is needed.
  const IPPredicatedCFG &IPCFG =
      PAM.getResult<IPPredCFGAnalysis>(P).getVecCFG();
  const auto &IPLiveness = PAM.getResult<IPPredicatedLivenessAnalysis>(P);

  RunContext RC{
      P, PAM,
      PAM.getResult<IModuleFunctionAnalysisManagerPrototypeProxy>(P)
          .getManager(),
      IModule, Ctx, CG,
      IPCFG, IPLiveness,
      buildTraceAddrIndex(CG),
      TargetAddressHostResolver,
      // Function pointer → integer. `reinterpret_cast<uintptr_t>` on a
      // function pointer is impl-defined-but-portable on every target
      // Luthier supports (POSIX AMD64/aarch64). This raw address is what
      // the hostcall FUNCTION_CALL service will dereference on the host
      // side.
      static_cast<std::uint64_t>(
          reinterpret_cast<std::uintptr_t>(TargetAddressHostResolver)),
      /*SiteIdx=*/0,
  };

  // Resolve the payload shadow handles up front — they're the same
  // llvm::Function*s for every site. The trait's Parser carries the
  // handle→symbol mapping; the corresponding `llvm::Function` lives in the
  // IModule under that symbol name. `EmitAndReturn` above already knows to
  // switch to PA::none() once we've reached this point since
  // `linkParserModuleIntoIModule` mutated the IModule.
  auto ResolveHandle = [&](auto *HostHandle) -> llvm::Expected<llvm::Function *> {
    if (llvm::Function *F = OffloadParser->getLLVMHandle<llvm::Function>(IModule, HostHandle))
      return F;
    return LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
        "failed to resolve device-side symbol '{0:x}' in the "
        "instrumentation module after linking the offload bundle.",
        HostHandle));
  };

  auto BindHandle = [&](llvm::Function *&Dst, auto *HostHandle) -> llvm::Error {
    auto FnOrErr = ResolveHandle(HostHandle);
    LUTHIER_RETURN_ON_ERROR(FnOrErr.takeError());
    Dst = *FnOrErr;
    return llvm::Error::success();
  };

  using TE = EntryPointTraceFunctionEntry;
  if (auto Err = BindHandle(RC.PatchRegSingleFn, &patchRegSingle))
    return EmitAndReturn(std::move(Err), /*Mutated=*/true);
  if (auto Err = BindHandle(RC.PatchRegMultiHookByN[0],
                            &patchRegMulti<TE>))
    return EmitAndReturn(std::move(Err), /*Mutated=*/true);
  if (auto Err = BindHandle(RC.PatchRegMultiHookByN[1],
                            &patchRegMulti<TE, TE>))
    return EmitAndReturn(std::move(Err), /*Mutated=*/true);
  if (auto Err = BindHandle(RC.PatchRegMultiHookByN[2],
                            &patchRegMulti<TE, TE, TE>))
    return EmitAndReturn(std::move(Err), /*Mutated=*/true);
  if (auto Err = BindHandle(RC.PatchRegMultiHookByN[3],
                            &patchRegMulti<TE, TE, TE, TE>))
    return EmitAndReturn(std::move(Err), /*Mutated=*/true);
  if (auto Err = BindHandle(RC.PatchRegMultiHookByN[4],
                            &patchRegMulti<TE, TE, TE, TE, TE>))
    return EmitAndReturn(std::move(Err), /*Mutated=*/true);

  // NOTE: marking these hooks' parameters \c inreg here (via
  // \c Argument::addAttr after \c linkParserModuleIntoIModule) was tried and
  // is a no-op on gfx942: the payload already receives them in SGPRs.
  // Verified by A/B on the resulting MIR — with and without the attribute the
  // payload's entry is identical:
  //   liveins: $sgpr4_sgpr5, $sgpr8_sgpr9
  // and the emitted code is byte-for-byte the same. The \c v_readlane_b32
  // s4/s5/s8/s9, v10, <lane> sequence at the payload entry is the MIR
  // lowering marshalling those SGPR arguments out of the state value array,
  // not a bypass of the calling convention.
  //
  // It may still be worth revisiting for the 4- and 5-pair specializations:
  // Clang's AMDGPU ABI coerces the leading pairs to scalars and spills the
  // rest to a \c ptr addrspace(5) byref stack slot (see \c buildMultiHookArgs),
  // and those byref parameters do reach the callee through scratch. Neither
  // specialization is exercised by a single-callee patch site, so that path is
  // untested here.

  for (llvm::MachineInstr *MI : InstrsToRewrite) {
    if (auto Err = rewriteIfRelevant(RC, *MI))
      return EmitAndReturn(std::move(Err), /*Mutated=*/true);
  }

  // The rewrites edited the lifted IR of the target functions in place, so
  // \c TraceFunctionTranslationAnalysis stays valid with nothing left to
  // re-translate. Finish the IR bookkeeping, then invalidate the IR-level
  // analyses of each edited function except the machine function itself.
  {
    llvm::FunctionAnalysisManager &TargetFAM =
        PAM.getResult<TargetFunctionAnalysisManagerPrototypeProxy>(P)
            .getManager();
    llvm::PreservedAnalyses IRPA = llvm::PreservedAnalyses::none();
    IRPA.preserve<llvm::MachineFunctionAnalysis>();
    for (auto &[MF, Patcher] : RC.IRPatchers) {
      if (!Patcher->isMutated())
        continue;
      Patcher->finalize();
      TargetFAM.invalidate(Patcher->getFunction(), IRPA);
    }
  }

  // Every injected payload that was going to reference a device-side
  // hook has now been emitted, so the `used` pin HIP-Clang applied to
  // each Parser::patchReg* declaration is now the only thing keeping the
  // unreferenced variants alive. Strip them out of `@llvm.used` and
  // `@llvm.compiler.used` so downstream DCE can drop the dead
  // specializations (and their unused shadow handles).
  llvm::SmallPtrSet<llvm::Constant *, 8> HookFns;
  HookFns.insert(RC.PatchRegSingleFn);
  for (llvm::Function *H : RC.PatchRegMultiHookByN)
    HookFns.insert(H);
  llvm::removeFromUsedLists(IModule, [&](llvm::Constant *C) {
    return C && HookFns.contains(C->stripPointerCasts());
  });

  llvm::PreservedAnalyses PA = MakeResultPA();
  // PA.preserve<TargetModuleAnalysisManagerPrototypeProxy>();
  // PA.preserve<TargetFunctionAnalysisManagerPrototypeProxy>();
  /// PA.preserve<llvm::FunctionAnalysisManagerModuleProxy>();
  /// PA.preserve<llvm::CGSCCAnalysisManagerModuleProxy>();
  /// PA.preserve<TargetMachineFunctionAnalysisManagerPrototypeProxy>();
  /// PA.preserve<IModuleAnalysisManagerPrototypeProxy>();
  // PA.preserve<IModuleFunctionAnalysisManagerPrototypeProxy>();
  // PA.preserve<IModuleMachineFunctionAnalysisManagerPrototypeProxy>();
  return PA;
}

} // namespace luthier

#endif // __HIP_DEVICE_COMPILE__
