//===-- IntrinsicMIRLoweringPass.h ------------------------------*- C++ -*-===//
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
/// Describes the Intrinsic MIR Lowering Pass, in charge of:
/// - Discovering inline assembly placeholder instructions of Luthier intrinsics
/// inside the instrumentation module and replacing them with the appropriate
/// sequence of machine instructions.
/// - Lowering \c readReg and \c writeReg intrinsics inside injected payloads.
/// - Emitting setup and teardown instructions inside injected payload for
/// extracting all active lanes of the SVA WWM register into virtual SGPRs and
/// putting them back in their appropriate SVA lane at the very end.
/// - Loading threadIdx.* stored at +4 DWORD of the instrumentation stack into
/// the appropriate VGPR of the injected payload functions that require it.
//===----------------------------------------------------------------------===//
#ifndef LUTHIER_TOOL_CODE_GEN_INTRINSIC_MIR_LOWERING_PASS_H
#define LUTHIER_TOOL_CODE_GEN_INTRINSIC_MIR_LOWERING_PASS_H
#include "luthier/Intrinsic/IntrinsicProcessor.h"
#include "luthier/ToolCodeGen/IntrinsicProcessorsAnalysis.h"
#include "luthier/ToolCodeGen/Prototype.h"
#include <llvm/IR/PassManager.h>

namespace llvm {
class MachineFunction;
} // namespace llvm

namespace luthier {

class StateValueArraySpecs;

class InjectedPayloadAndInstPoint;
class SVStorageAndLoadLocations;

class IntrinsicMIRLoweringPass
    : public llvm::RequiredPassInfoMixin<IntrinsicMIRLoweringPass> {
private:
  bool processMachineFunction(
      llvm::MachineFunction &MF, bool IsInjectedPayload,
      const IntrinsicsProcessorsAnalysis::Result &IntrinsicsProcessors,
      const StateValueArraySpecs &SVASpecs, llvm::MCRegister SVAVGPR);

  bool lowerIntrinsics(Prototype &IP, PrototypeAnalysisManager &IPAM,
                       const StateValueArraySpecs &SVASpecs,
                       const InjectedPayloadAndInstPoint &IPIP,
                       const SVStorageAndLoadLocations &SVLocations);

public:
  IntrinsicMIRLoweringPass() = default;

  llvm::PreservedAnalyses run(Prototype &IP, PrototypeAnalysisManager &IPAM);
};

} // namespace luthier

#endif
