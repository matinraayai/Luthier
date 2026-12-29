//===-- MachineInstrTraceAddressAnalysis.cpp ----------------------*-C++-*-===//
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
#include "luthier/ToolCodeGen/MachineInstrTraceAddressAnalysis.h"
#include "luthier/LLVM/streams.h"
#include "luthier/ToolCodeGen/MemoryAllocationAccessor.h"
#include "luthier/ToolCodeGen/TargetMachineInstrMDNode.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineFunctionAnalysisManager.h"
#include "llvm/CodeGen/MachinePassManager.h"
#include "llvm/IR/Analysis.h"
#include <cstdlib>

#undef DEBUG_TYPE
#define DEBUG_TYPE "luthier-mir-trace-address"

namespace luthier {

llvm::AnalysisKey MachineInstrTraceAddressAnalysis::Key;

bool MachineInstrTraceAddressAnalysis::Result::invalidate(
    llvm::MachineFunction &MF, const llvm::PreservedAnalyses &PA,
    llvm::MachineFunctionAnalysisManager::Invalidator &Inv) {
  auto PAC = PA.getChecker<MachineInstrTraceAddressAnalysis>();
  return !PAC.preserved() && !PAC.preservedSet<llvm::AllAnalysesOn<llvm::MachineFunction>>();
}

MachineInstrTraceAddressAnalysis::Result MachineInstrTraceAddressAnalysis::run(
    llvm::MachineFunction &MF, llvm::MachineFunctionAnalysisManager &MFAM) {
  LLVM_DEBUG(
      dbgs() << "[MachineInstrTraceAddressAnalysis] Running analysis for "
                   << MF.getName() << "\n";);

  MIToTraceAddr MIToTraceAddrMap;

  for (llvm::MachineBasicBlock &MBB : MF) {
    for (llvm::MachineInstr &MI : MBB) {
      auto *MDNode = TargetMachineInstrMDNode::getInstrMDNodeIfExists(MI);
      if (!MDNode)
        continue;

      std::optional<uint64_t> TraceAddrOpt = MDNode->getTraceInstrAddress();
      if (!TraceAddrOpt)
        continue;

      uint64_t TraceAddr = *TraceAddrOpt;

      MIToTraceAddrMap[&MI] = TraceAddr;

      LLVM_DEBUG(dbgs()
                 << llvm::formatv("[MachineInstrTraceAddressAnalysis] Cached "
                                  "MI at Trace Addr {0:x}\n",
                                  TraceAddr));
    }
  }

  return Result(std::move(MIToTraceAddrMap));
}

} // namespace luthier
