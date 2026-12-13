//===-- InstrumentationStack.h ----------------------------------*- C++ -*-===//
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
/// Defines \c luthier::InstrumentationStack, the device memory instrumented
/// kernels use as their instrumentation stack (see the "Extended kernarg
/// buffer ABI" in \c InstrumentedKernelLoaderAndLauncher.h ).
//===----------------------------------------------------------------------===//
#ifndef LUTHIER_TOOLING_INSTRUMENTATION_STACK_H
#define LUTHIER_TOOLING_INSTRUMENTATION_STACK_H

#include "luthier/Rocprofiler/ApiTableSnapshot.h"
#include <array>
#include <cstdint>
#include <hsa/hsa.h>
#include <hsa/hsa_api_trace.h>
#include <hsa/hsa_ext_amd.h>
#include <llvm/ADT/DenseMap.h>
#include <llvm/Support/Error.h>

namespace luthier {

/// \brief Per-agent instrumentation stack memory, owned by a tool and reused
/// across instrumented launches.
///
/// On construction, queries every GPU agent for what describing and sizing
/// its instrumentation stack needs (GFX IP version, HSA profile, the bytes
/// per lane needed to spill a wavefront's whole register file, and the
/// coarse-grained device pool to allocate from) and allocates an initial
/// stack buffer on each of them. The destructor frees every buffer.
///
/// An instrumented dispatch indexes its stack by its linear wavefront id, so
/// the bytes a launch needs scale with its grid; \c prepareForDispatch grows
/// an agent's buffer when a launch needs more than it holds. A buffer is raw
/// device memory shared by every launch on its agent, whatever their
/// wavefront size: the per-wave slice size and the buffer resource
/// descriptor are derived per launch from the launch's own wavefront size,
/// not from what HSA reports for the agent.
///
/// Not thread-safe, and a buffer may only back one dispatch at a time:
/// \c InstrumentedKernelLoaderAndLauncher::launchInstrumented only returns
/// once its dispatch has completed, so launches that share an
/// \c InstrumentationStack must not overlap.
class InstrumentationStack {
public:
  /// Description of an agent's stack buffer prepared for one dispatch.
  struct DispatchStack {
    /// Base of the agent's stack buffer.
    void *Base{nullptr};
    /// Bytes of the buffer the dispatch uses.
    uint64_t Size{0};
    /// Per-wavefront slice size, in bytes.
    uint32_t PerWaveSize{0};
    /// Swizzled buffer resource descriptor covering \c Size bytes at \c Base.
    std::array<uint32_t, 4> VSharp{};
  };

  /// Queries every GPU agent and allocates an initial stack on each, sized
  /// for \p InitialWavesPerAgent wave64 wavefronts. 0 sizes it for every
  /// wavefront the agent can hold resident at once (compute units x maximum
  /// waves per compute unit). Sets \p Err on failure.
  InstrumentationStack(
      const rocprofiler::HsaApiTableSnapshot<::CoreApiTable> &CoreApi,
      const rocprofiler::HsaApiTableSnapshot<::AmdExtTable> &AmdExt,
      llvm::Error &Err, uint64_t InitialWavesPerAgent = 0);

  /// Frees every agent's stack buffer.
  ~InstrumentationStack();

  InstrumentationStack(const InstrumentationStack &) = delete;
  InstrumentationStack &operator=(const InstrumentationStack &) = delete;
  InstrumentationStack(InstrumentationStack &&) = delete;
  InstrumentationStack &operator=(InstrumentationStack &&) = delete;

  /// Makes \p Agent 's buffer large enough for \p Packet launched with
  /// wavefront size \p WaveSize, growing it if needed (the previous buffer is
  /// freed, so it must not back a dispatch still in flight), and describes
  /// it for the dispatch.
  llvm::Expected<DispatchStack>
  prepareForDispatch(hsa_agent_t Agent,
                     const hsa_kernel_dispatch_packet_t &Packet,
                     uint32_t WaveSize);

  /// \returns the number of wavefronts launched by \p Packet with wavefront
  /// size \p WaveSize, counted the way the instrumented kernel's prologue
  /// indexes them: <tt>ceil(gx/wx) * ceil(gy/wy) * ceil(gz/wz) *
  /// ceil(wx*wy*wz / WaveSize)</tt>. Errors on a zero grid or work-group size
  /// and on overflow.
  static llvm::Expected<uint64_t>
  getNumWavesInDispatch(const hsa_kernel_dispatch_packet_t &Packet,
                        uint32_t WaveSize);

  /// Builds the swizzled buffer resource descriptor of an instrumentation
  /// stack based at \p Base and \p NumRecords bytes long, for a dispatch with
  /// wavefront size \p WaveSize on a GFX IP of major version \p GfxMajor .
  /// Mirrors ROCr's \c AqlQueue::InitScratchSRD ; on gfx10+, where the CP
  /// fills in the queue scratch descriptor's \c INDEX_STRIDE per dispatch,
  /// it is set here from \p WaveSize instead.
  static std::array<uint32_t, 4> buildVSharp(unsigned GfxMajor,
                                             bool FullProfile, uint64_t Base,
                                             uint32_t NumRecords,
                                             uint32_t WaveSize);

private:
  /// Everything about an agent's instrumentation stack.
  struct AgentStack {
    /// Major version of the agent's GFX IP; selects the V# encoding.
    unsigned GfxMajor{0};
    /// True iff the agent runs the HSA full profile; sets the V#'s \c ATC bit
    /// on gfx9, as ROCr does.
    bool FullProfile{false};
    /// Bytes per work-item needed to spill every VGPR, AGPR and SGPR of a
    /// wavefront, plus the instrumentation stack's reserved slots.
    uint32_t RegisterSpillBytesPerLane{0};
    /// Coarse-grained device-local pool the buffer is allocated from.
    hsa_amd_memory_pool_t Pool{};
    /// The buffer, and its size in bytes.
    void *Buffer{nullptr};
    uint64_t Capacity{0};
  };

  /// \returns the per-wavefront stack size of a launch with wavefront size
  /// \p WaveSize on \p AS : \c -luthier-instr-scratch-bytes-per-wave if it is
  /// non-zero, otherwise <tt>RegisterSpillBytesPerLane * WaveSize</tt>.
  static llvm::Expected<uint32_t> getPerWaveSize(const AgentStack &AS,
                                                 uint32_t WaveSize);

  llvm::Error initAgent(hsa_agent_t Agent, uint64_t InitialWaves);

  llvm::Error grow(AgentStack &AS, uint64_t Size);

  const rocprofiler::HsaApiTableSnapshot<::CoreApiTable> &CoreApi;
  const rocprofiler::HsaApiTableSnapshot<::AmdExtTable> &AmdExt;

  /// Per-agent stacks, keyed by agent handle.
  llvm::DenseMap<uint64_t, AgentStack> Agents;
};

} // namespace luthier

#endif
