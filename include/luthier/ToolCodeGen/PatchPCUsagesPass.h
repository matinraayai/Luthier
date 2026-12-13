//===-- PatchPCUsagesPass.h -------------------------------------*- C++ -*-===//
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
/// Declares \c PatchPCUsagesPass — a Prototype-level pass that
/// rewrites the PC-operating machine instructions of the target module so the
/// lifted code can execute at a runtime address different from the trace
/// address it was discovered at. Concretely, it patches every trace
/// \c S_GETPC_B64 / \c S_SETPC_B64 / \c S_SWAPPC_B64 / \c S_CALL_B64 /
/// \c S_ADD_PC_i64 in the target module. \c S_CBRANCH_*_FORK and
/// \c S_CBRANCH_JOIN are skipped.
//===----------------------------------------------------------------------===//
#ifndef LUTHIER_TOOL_CODE_GEN_PATCH_PC_USAGES_PASS_H
#define LUTHIER_TOOL_CODE_GEN_PATCH_PC_USAGES_PASS_H
#include "luthier/ToolCodeGen/Prototype.h"
#include "luthier/ToolCodeGen/ToolDeviceCodeOffloadParser.h"
#include <cstdint>
#include <llvm/IR/PassManager.h>
#include <memory>

namespace luthier {

class PrototypeCallGraph;

/// \brief Prototype-level pass that rewrites the target module's trace
/// PC-operating instructions so the code becomes relocatable.
class PatchPCUsagesPass
    : public llvm::RequiredPassInfoMixin<PatchPCUsagesPass> {
public:
  /// One entry of the \c EntryPointToTraceFunctionAddrMap
  /// table: a trace function's entry point address and its associated
  /// LLVM \c Function's handle address in the loaded tool module.
  struct EntryPointTraceFunctionEntry {
    uint64_t TraceAddr;
    uint64_t FnHandleAddr;
  };

  /// \name Segmented layout of \c EntryPointToTraceFunctionAddrMap
  ///
  /// The runtime table is an append-only array of entries split into
  /// \c MapNumSegments segments that are allocated on demand and never moved
  /// or freed while the table is live. Segment \c k holds
  /// <tt>16 << k</tt> entries and starts at global index
  /// <tt>16 * (2^k - 1)</tt>, so a global index maps to a
  /// <tt>(segment, offset)</tt> pair with a single count-leading-zeros.
  ///
  /// Because entries never move, readers need no lock: they acquire-load the
  /// live entry count and scan below it. The only writer is the
  /// \c initEntryPointToTraceFunctionAddrMap ctor of a loaded code object,
  /// which the host serializes (it only loads a device function from the
  /// serialized miss callback, and a kernel's own ctor runs before the
  /// kernel is ever dispatched). The writer stores the entries, then
  /// release-stores the count.
  /// @{
  static constexpr unsigned MapSegmentBaseLog2 = 4;
  static constexpr unsigned MapNumSegments = 24;

  static constexpr unsigned getMapSegment(uint32_t Idx) {
    return 31u - static_cast<unsigned>(
                     __builtin_clz((Idx >> MapSegmentBaseLog2) + 1u));
  }

  static constexpr uint32_t getMapSegmentStart(unsigned Seg) {
    return ((1u << Seg) - 1u) << MapSegmentBaseLog2;
  }

  static constexpr uint32_t getMapSegmentCapacity(unsigned Seg) {
    return 1u << (Seg + MapSegmentBaseLog2);
  }
  /// @}

  /// \name Device-side hash index over the runtime table
  ///
  /// Waves resolve a trace address through a fixed-capacity open-addressing
  /// index (linear probing, \c TraceAddr == 0 marks an empty slot) instead of
  /// scanning the segmented log. The single writer stores a slot's
  /// \c FnHandleAddr before its \c TraceAddr and publishes both through the
  /// release store of the table's size; a reader that sees a key whose value
  /// still reads 0 treats it as a miss and lets the host resolve it. Bit 0 of
  /// a stored \c FnHandleAddr flags an entry appended after the enclosing
  /// kernel's own seed (code loaded while waves may run, so a hit on it needs
  /// an instruction-cache invalidation). Entries that do not fit in a full
  /// index stay in the log and are served by the host.
  /// @{
  static constexpr unsigned MapHashLog2 = 12;
  static constexpr uint32_t MapHashCapacity = 1u << MapHashLog2;
  static constexpr uint64_t MapHashDynamicBit = 1;

  static constexpr uint32_t getMapHashSlot(uint64_t TraceAddr) {
    return static_cast<uint32_t>(((TraceAddr >> 2) * 0x9E3779B97F4A7C15ull) >>
                                 (64 - MapHashLog2));
  }
  /// @}

  /// Signature of the host callback. Matches the argument layout the AMD
  /// hostcall \c FUNCTION_CALL service uses: \p Out is a 2-word out
  /// buffer, \p In is a 7-word in buffer.
  ///
  ///   \c In[0] — unresolved trace address the device is asking about;
  ///   \c In[1] — address of the AQL dispatch packet that launched the
  ///              calling wave (read on-device via
  ///              \c __builtin_amdgcn_dispatch_ptr) — disambiguates
  ///              simultaneous dispatches when the pass's loaded modules
  ///              collide;
  ///   \c In[2] — address of \c EntryPointToTraceFunctionAddrMapSegments (an
  ///              \c EntryPointTraceFunctionEntry*[MapNumSegments]);
  ///   \c In[3] — address of \c EntryPointToTraceFunctionAddrMapSize
  ///              (a \c uint32_t*), the published live-entry count;
  ///   \c Out[0] — resolved LLVM \c Function's handle address the device
  ///              should jump to.
  ///
  /// No device-side lock is held across the hostcall. Many waves may miss
  /// on the same address concurrently; the callback must be serialized and
  /// re-check the table before instrumenting, so only the first miss loads
  /// the device function and the rest are served from the table.
  using TargetAddressHostResolverFn = void (*)(uint64_t Out[2],
                                               const uint64_t In[7]);

  /// \param TargetAddressHostResolver raw host function pointer instrumentation
  /// logic has to call in order to resolve missing target function addresses
  /// \param Err Error in case of failure to construct the pass
  explicit PatchPCUsagesPass(
      TargetAddressHostResolverFn TargetAddressHostResolver, llvm::Error &Err);

  llvm::PreservedAnalyses run(Prototype &P, PrototypeAnalysisManager &PAM);

private:
  class Parser : public ToolDeviceCodeOffloadParserTrait<Parser> {
  public:
    using ToolDeviceCodeOffloadParserTrait::ToolDeviceCodeOffloadParserTrait;
  };

  llvm::Error emitEntryPointSeed(Prototype &P) const;

  llvm::Error bindRuntimeTableToEnclosingKernel(Prototype &P) const;

  llvm::Error handleEntryPointToTraceFunctionAddrMapCtorDtor(
    Prototype &P, const EntryPoint &EP, const PrototypeCallGraph &CG) const;

  /// Resolver method called when there are no instrumented entries for an
  /// entry point
  TargetAddressHostResolverFn TargetAddressHostResolver;

  /// \c ToolDeviceCodeOffloaderParser instance used to parse the device bitcode
  std::unique_ptr<Parser> OffloadParser;
};

} // namespace luthier

#endif // LUTHIER_TOOL_CODE_GEN_PATCH_PC_USAGES_PASS_H
