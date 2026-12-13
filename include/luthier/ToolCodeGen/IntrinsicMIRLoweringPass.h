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
class LivePhysRegs;
class MachineFunction;
class MachineInstr;
} // namespace llvm

namespace luthier {

class InjectedPayloadSideEffects;

class StateValueArraySpecs;

class InjectedPayloadAndInstPoint;
class SVStorageAndLoadLocations;
struct InstPointSVALoadPlan;

class IntrinsicMIRLoweringPass
    : public llvm::RequiredPassInfoMixin<IntrinsicMIRLoweringPass> {
private:
  /// Lowers the Luthier intrinsic inline assembly placeholders of \p MF using
  /// their registered processors; Other inline assembly is left unchanged.
  /// Emits an error if a \c luthier::readReg or \c luthier::writeReg is
  /// encountered.
  bool lowerIntrinsics(
      llvm::MachineFunction &MF,
      const IntrinsicsProcessorsAnalysis::Result &IntrinsicsProcessors);

  /// Lowers the intrinsics of the injected payload \p MF, and emits its SVA
  /// setup/teardown and the accesses to the app registers declared by its
  /// \p PatchPoint
  /// \param LoadPlan the SVA load plan of \p PatchPoint
  /// \param LiveAtPatchPoint registers live-out of \p PatchPoint, or
  /// \c nullptr if unknown (every frame spill lane is then preserved)
  bool processInjectedPayload(
      llvm::MachineFunction &MF,
      const IntrinsicsProcessorsAnalysis::Result &IntrinsicsProcessors,
      const StateValueArraySpecs &SVASpecs,
      const llvm::MachineInstr &PatchPoint,
      const InstPointSVALoadPlan &LoadPlan,
      const llvm::LivePhysRegs *LiveAtPatchPoint,
      const InjectedPayloadSideEffects &SideEffects);

public:
  IntrinsicMIRLoweringPass() = default;

  llvm::PreservedAnalyses run(Prototype &IP, PrototypeAnalysisManager &IPAM);
};

} // namespace luthier

#endif
