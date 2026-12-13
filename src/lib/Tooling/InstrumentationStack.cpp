//===-- InstrumentationStack.cpp ------------------------------------------===//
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
/// Implements \c luthier::InstrumentationStack.
//===----------------------------------------------------------------------===//
#include "luthier/Tooling/InstrumentationStack.h"
#include "luthier/Common/ErrorCheck.h"
#include "luthier/Common/GenericLuthierError.h"
#include "luthier/HSA/Agent.h"
#include "luthier/HSA/HsaError.h"
#include "luthier/HSA/ISA.h"
#include "luthier/HSA/MemoryPool.h"
#include "luthier/LLVM/streams.h"
#include "luthier/ToolCodeGen/MIRConvenience.h"
#include <Utils/AMDGPUBaseInfo.h>
#include <algorithm>
#include <llvm/ADT/SmallVector.h>
#include <llvm/MC/MCSubtargetInfo.h>
#include <llvm/MC/TargetRegistry.h>
#include <llvm/Support/CommandLine.h>
#include <llvm/Support/Debug.h>
#include <llvm/Support/FormatVariadic.h>
#include <llvm/Support/MathExtras.h>
#include <llvm/TargetParser/AMDGPUTargetParser.h>
#include <memory>

#define DEBUG_TYPE "luthier-instrumentation-stack"

namespace luthier {

/// Per-wavefront size of the instrumentation stack every instrumented
/// dispatch is launched with; see \c InstrumentationStack::getPerWaveSize .
static llvm::cl::opt<uint32_t> InstrScratchBytesPerWave(
    "luthier-instr-scratch-bytes-per-wave",
    llvm::cl::desc("Bytes of instrumentation stack (scratch) given to every "
                   "wavefront of an instrumented dispatch. Must be a multiple "
                   "of 4 x the wavefront size. 0 (the default) sizes it to "
                   "spill every VGPR, AGPR and SGPR of one wavefront"),
    llvm::cl::init(0));

InstrumentationStack::InstrumentationStack(
    const rocprofiler::HsaApiTableSnapshot<::CoreApiTable> &CoreApi,
    const rocprofiler::HsaApiTableSnapshot<::AmdExtTable> &AmdExt,
    llvm::Error &Err, uint64_t InitialWavesPerAgent)
    : CoreApi(CoreApi), AmdExt(AmdExt) {
  llvm::ErrorAsOutParameter EAO(&Err);
  llvm::SmallVector<hsa_agent_t, 4> GpuAgents;
  if ((Err = hsa::getAllAgentsWithDeviceType<HSA_DEVICE_TYPE_GPU>(
           CoreApi.getTable(), GpuAgents)))
    return;
  for (hsa_agent_t Agent : GpuAgents)
    if ((Err = initAgent(Agent, InitialWavesPerAgent)))
      return;
}

InstrumentationStack::~InstrumentationStack() {
  for (auto &[Handle, AS] : Agents) {
    if (AS.Buffer != nullptr)
      llvm::consumeError(hsa::memoryPoolFree(AmdExt.getTable(), AS.Buffer));
    AS.Buffer = nullptr;
    AS.Capacity = 0;
  }
}

llvm::Error InstrumentationStack::initAgent(hsa_agent_t Agent,
                                            uint64_t InitialWaves) {
  const auto Core = CoreApi.getTable();
  AgentStack AS;

  llvm::SmallVector<hsa_isa_t, 1> ISAs;
  LUTHIER_RETURN_ON_ERROR(hsa::agentGetSupportedISAs(Core, Agent, ISAs));
  LUTHIER_RETURN_ON_ERROR(LUTHIER_GENERIC_ERROR_CHECK(
      !ISAs.empty(),
      llvm::formatv("Agent {0:x} does not support any ISA, so its "
                    "instrumentation stack cannot be described",
                    Agent.handle)));
  auto TTOrErr = hsa::isaGetTargetTriple(Core, ISAs.front());
  LUTHIER_RETURN_ON_ERROR(TTOrErr.takeError());
  auto CPUOrErr = hsa::isaGetGPUName(Core, ISAs.front());
  LUTHIER_RETURN_ON_ERROR(CPUOrErr.takeError());
  auto FSOrErr = hsa::isaGetSubTargetFeatures(Core, ISAs.front());
  LUTHIER_RETURN_ON_ERROR(FSOrErr.takeError());

  AS.GfxMajor = llvm::AMDGPU::getIsaVersion(*CPUOrErr).Major;
  LUTHIER_RETURN_ON_ERROR(LUTHIER_GENERIC_ERROR_CHECK(
      AS.GfxMajor >= 9,
      llvm::formatv("Agent {0:x} ({1}) predates gfx9; Luthier's "
                    "instrumentation stack does not support it",
                    Agent.handle, *CPUOrErr)));

  hsa_profile_t Profile;
  LUTHIER_RETURN_ON_ERROR(LUTHIER_HSA_CALL_ERROR_CHECK(
      Core.callFunction<hsa_agent_get_info>(Agent, HSA_AGENT_INFO_PROFILE,
                                            &Profile),
      llvm::formatv("Failed to query the profile of agent {0:x}",
                    Agent.handle)));
  AS.FullProfile = Profile == HSA_PROFILE_FULL;

  // The register file of one wavefront, as the AMDGPU backend describes the
  // agent's subtarget.
  std::string TgtErr;
  const llvm::Target *TheTarget =
      llvm::TargetRegistry::lookupTarget(*TTOrErr, TgtErr);
  LUTHIER_RETURN_ON_ERROR(LUTHIER_GENERIC_ERROR_CHECK(
      TheTarget != nullptr,
      llvm::formatv("TargetRegistry::lookupTarget failed for triple {0}: {1} "
                    "(is the AMDGPU target registered?)",
                    TTOrErr->str(), TgtErr)));
  std::unique_ptr<llvm::MCSubtargetInfo> STI(TheTarget->createMCSubtargetInfo(
      *TTOrErr, *CPUOrErr, FSOrErr->getString()));
  LUTHIER_RETURN_ON_ERROR(LUTHIER_GENERIC_ERROR_CHECK(
      STI != nullptr,
      llvm::formatv("createMCSubtargetInfo returned nullptr for {0}",
                    *CPUOrErr)));
  namespace IsaInfo = llvm::AMDGPU::IsaInfo;
  const unsigned ArchVGPRs = IsaInfo::getAddressableNumArchVGPRs(*STI);
  // On gfx90a+ the addressable VGPRs already include the AGPRs of the
  // unified register file; on gfx908 the AGPRs are a separate file of the
  // same size as the arch VGPR file.
  unsigned VGPRs =
      std::max(IsaInfo::getAddressableNumVGPRs(*STI,
                                               /*DynamicVGPRBlockSize=*/0),
               ArchVGPRs);
  if (llvm::AMDGPU::hasMAIInsts(*STI) && !llvm::AMDGPU::isGFX90A(*STI))
    VGPRs += ArchVGPRs;
  const unsigned SGPRs =
      IsaInfo::getMaxNumSGPRs(*STI, /*WavesPerEU=*/1, /*Addressable=*/true) +
      IsaInfo::getNumExtraSGPRs(*STI, /*VCCUsed=*/true, /*FlatScrUsed=*/true,
                                /*XNACKUsed=*/true);
  AS.RegisterSpillBytesPerLane = static_cast<uint32_t>(llvm::alignTo(
      InstrumentationSlotsReservation + 4 * (VGPRs + SGPRs), 16));

  auto PoolOrErr = hsa::agentFindCoarseGrainedPool(AmdExt.getTable(), Agent);
  LUTHIER_RETURN_ON_ERROR(PoolOrErr.takeError());
  LUTHIER_RETURN_ON_ERROR(LUTHIER_GENERIC_ERROR_CHECK(
      PoolOrErr->has_value(),
      llvm::formatv("Agent {0:x} exposes no coarse-grained memory pool to "
                    "back instrumentation stacks",
                    Agent.handle)));
  AS.Pool = **PoolOrErr;

  // Initial size: by default, every wavefront the agent can hold resident.
  // Sized for wave64, the larger of the two per-wave slices, since the same
  // buffer backs wave64 and wave32 launches alike.
  if (InitialWaves == 0) {
    uint32_t NumCUs = 0;
    uint32_t MaxWavesPerCU = 0;
    LUTHIER_RETURN_ON_ERROR(LUTHIER_HSA_CALL_ERROR_CHECK(
        Core.callFunction<hsa_agent_get_info>(
            Agent,
            static_cast<hsa_agent_info_t>(
                HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT),
            &NumCUs),
        llvm::formatv("Failed to query the compute unit count of agent {0:x}",
                      Agent.handle)));
    LUTHIER_RETURN_ON_ERROR(LUTHIER_HSA_CALL_ERROR_CHECK(
        Core.callFunction<hsa_agent_get_info>(
            Agent,
            static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_MAX_WAVES_PER_CU),
            &MaxWavesPerCU),
        llvm::formatv("Failed to query the max waves per CU of agent {0:x}",
                      Agent.handle)));
    InitialWaves = static_cast<uint64_t>(NumCUs) * MaxWavesPerCU;
  }
  auto PerWaveOrErr = getPerWaveSize(AS, /*WaveSize=*/64);
  LUTHIER_RETURN_ON_ERROR(PerWaveOrErr.takeError());
  if (InitialWaves != 0)
    LUTHIER_RETURN_ON_ERROR(grow(AS, InitialWaves * *PerWaveOrErr));

  LLVM_DEBUG(luthier::dbgs() << llvm::formatv(
                 "[InstrumentationStack] agent {0:x} ({1}): {2} VGPRs + {3} "
                 "SGPRs per wave, {4} stack bytes per lane, initial buffer "
                 "{5} bytes\n",
                 Agent.handle, *CPUOrErr, VGPRs, SGPRs,
                 AS.RegisterSpillBytesPerLane, AS.Capacity));
  Agents.try_emplace(Agent.handle, AS);
  return llvm::Error::success();
}

llvm::Error InstrumentationStack::grow(AgentStack &AS, uint64_t Size) {
  if (Size <= AS.Capacity)
    return llvm::Error::success();
  const auto AmdExtTbl = AmdExt.getTable();
  if (AS.Buffer != nullptr) {
    LUTHIER_RETURN_ON_ERROR(hsa::memoryPoolFree(AmdExtTbl, AS.Buffer));
    AS.Buffer = nullptr;
    AS.Capacity = 0;
  }
  auto BufOrErr = hsa::memoryPoolAllocate(AmdExtTbl, AS.Pool, Size);
  if (!BufOrErr)
    return llvm::joinErrors(
        BufOrErr.takeError(),
        LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
            "Failed to allocate a {0}-byte instrumentation stack; consider "
            "lowering -luthier-instr-scratch-bytes-per-wave",
            Size)));
  AS.Buffer = *BufOrErr;
  AS.Capacity = Size;
  return llvm::Error::success();
}

llvm::Expected<InstrumentationStack::DispatchStack>
InstrumentationStack::prepareForDispatch(
    hsa_agent_t Agent, const hsa_kernel_dispatch_packet_t &Packet,
    uint32_t WaveSize) {
  auto It = Agents.find(Agent.handle);
  LUTHIER_RETURN_ON_ERROR(LUTHIER_GENERIC_ERROR_CHECK(
      It != Agents.end(),
      llvm::formatv("Agent {0:x} has no instrumentation stack", Agent.handle)));
  AgentStack &AS = It->second;

  auto PerWaveOrErr = getPerWaveSize(AS, WaveSize);
  LUTHIER_RETURN_ON_ERROR(PerWaveOrErr.takeError());
  auto NumWavesOrErr = getNumWavesInDispatch(Packet, WaveSize);
  LUTHIER_RETURN_ON_ERROR(NumWavesOrErr.takeError());
  bool Overflowed = false;
  const uint64_t Size = llvm::SaturatingMultiply(
      *NumWavesOrErr, uint64_t{*PerWaveOrErr}, &Overflowed);
  LUTHIER_RETURN_ON_ERROR(LUTHIER_GENERIC_ERROR_CHECK(
      !Overflowed,
      llvm::formatv("The instrumentation stack of a dispatch ({0} wavefronts "
                    "x {1} bytes) overflows 64 bits",
                    *NumWavesOrErr, *PerWaveOrErr)));
  LUTHIER_RETURN_ON_ERROR(grow(AS, Size));

  DispatchStack DS;
  DS.Base = AS.Buffer;
  DS.Size = Size;
  DS.PerWaveSize = *PerWaveOrErr;
  DS.VSharp = buildVSharp(
      AS.GfxMajor, AS.FullProfile, reinterpret_cast<uint64_t>(AS.Buffer),
      static_cast<uint32_t>(
          std::min<uint64_t>(Size, std::numeric_limits<uint32_t>::max())),
      WaveSize);
  return DS;
}

llvm::Expected<uint32_t>
InstrumentationStack::getPerWaveSize(const AgentStack &AS, uint32_t WaveSize) {
  if (InstrScratchBytesPerWave == 0)
    return AS.RegisterSpillBytesPerLane * WaveSize;
  LUTHIER_RETURN_ON_ERROR(LUTHIER_GENERIC_ERROR_CHECK(
      InstrScratchBytesPerWave % (4 * WaveSize) == 0,
      llvm::formatv("-luthier-instr-scratch-bytes-per-wave={0} is not a "
                    "multiple of {1} (4 bytes x {2} lanes)",
                    InstrScratchBytesPerWave.getValue(), 4 * WaveSize,
                    WaveSize)));
  return InstrScratchBytesPerWave.getValue();
}

llvm::Expected<uint64_t> InstrumentationStack::getNumWavesInDispatch(
    const hsa_kernel_dispatch_packet_t &Packet, uint32_t WaveSize) {
  const uint64_t Grid[3] = {Packet.grid_size_x, Packet.grid_size_y,
                            Packet.grid_size_z};
  const uint64_t Group[3] = {Packet.workgroup_size_x, Packet.workgroup_size_y,
                             Packet.workgroup_size_z};
  LUTHIER_RETURN_ON_ERROR(LUTHIER_GENERIC_ERROR_CHECK(
      WaveSize != 0, "The wavefront size of a dispatch cannot be zero"));
  uint64_t NumBlocks = 1;
  for (unsigned D = 0; D < 3; ++D) {
    LUTHIER_RETURN_ON_ERROR(LUTHIER_GENERIC_ERROR_CHECK(
        Grid[D] != 0 && Group[D] != 0,
        llvm::formatv("Dispatch has a zero grid ({0}) or work-group ({1}) "
                      "size in dimension {2}",
                      Grid[D], Group[D], D)));
    bool Overflowed = false;
    NumBlocks = llvm::SaturatingMultiply(
        NumBlocks, llvm::divideCeil(Grid[D], Group[D]), &Overflowed);
    LUTHIER_RETURN_ON_ERROR(LUTHIER_GENERIC_ERROR_CHECK(
        !Overflowed,
        "The number of work-groups in the dispatch overflows 64 bits"));
  }
  const uint64_t WavesPerBlock =
      llvm::divideCeil(Group[0] * Group[1] * Group[2], WaveSize);
  bool Overflowed = false;
  const uint64_t NumWaves =
      llvm::SaturatingMultiply(NumBlocks, WavesPerBlock, &Overflowed);
  LUTHIER_RETURN_ON_ERROR(LUTHIER_GENERIC_ERROR_CHECK(
      !Overflowed,
      "The number of wavefronts in the dispatch overflows 64 bits"));
  return NumWaves;
}

std::array<uint32_t, 4>
InstrumentationStack::buildVSharp(unsigned GfxMajor, bool FullProfile,
                                  uint64_t Base, uint32_t NumRecords,
                                  uint32_t WaveSize) {
  // Field values, as named in ROCr's registers.h.
  constexpr uint32_t SqSelX = 4, SqSelY = 5, SqSelZ = 6, SqSelW = 7;
  constexpr uint32_t BufNumFormatUInt = 4;
  constexpr uint32_t BufDataFormat32 = 4;
  constexpr uint32_t BufFormat32UInt = 0x14;
  constexpr uint32_t SqRsrcBuf = 0;
  /// INDEX_STRIDE encodes 8 << value lanes.
  const uint32_t IndexStride = WaveSize == 32 ? 2 : 3;

  std::array<uint32_t, 4> V{};
  // Word 0: BASE_ADDRESS[31:0].
  V[0] = static_cast<uint32_t>(Base);
  // Word 1: BASE_ADDRESS_HI[15:0], STRIDE[29:16] = 0, and SWIZZLE_ENABLE at
  // bit 31 (a 1-bit field) before gfx11, bits [31:30] (a 2-bit field) from
  // gfx11.
  V[1] = static_cast<uint32_t>(Base >> 32) & 0xffff;
  V[1] |= GfxMajor >= 11 ? (1u << 30) : (1u << 31);
  // Word 2: NUM_RECORDS.
  V[2] = NumRecords;
  // Word 3.
  uint32_t W3 = SqSelX | (SqSelY << 3) | (SqSelZ << 6) | (SqSelW << 9);
  if (GfxMajor <= 9) {
    W3 |= BufNumFormatUInt << 12;
    W3 |= BufDataFormat32 << 15;
    W3 |= 1u << 19; // ELEMENT_SIZE = 4 bytes
    W3 |= 3u << 21; // INDEX_STRIDE = 64; gfx9 only runs wave64
    W3 |= 1u << 23; // ADD_TID_ENABLE
    W3 |= (FullProfile ? 1u : 0u) << 24; // ATC
  } else {
    W3 |= BufFormat32UInt << 12;
    W3 |= IndexStride << 21;
    W3 |= 1u << 23; // ADD_TID_ENABLE
    if (GfxMajor == 10)
      W3 |= 1u << 24; // RESOURCE_LEVEL
    W3 |= 2u << 28;   // OOB_SELECT: no bounds check in swizzle mode
  }
  W3 |= SqRsrcBuf << 30;
  V[3] = W3;
  return V;
}

} // namespace luthier
