//===-- StateValueArraySpecs.cpp ------------------------------------------===//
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
/// Implements the state value array specs and its Prototype-level analysis.
//===----------------------------------------------------------------------===//
#include "luthier/ToolCodeGen/StateValueArraySpecs.h"
#include "luthier/ToolCodeGen/AMDGPUPreloadValueMapping.h"
#include "luthier/ToolCodeGen/FunctionAnnotations.h"
#include "luthier/ToolCodeGen/IPPredicatedLivenessPass.h"
#include "luthier/ToolCodeGen/InitialEntryPointAnalysis.h"
#include <AMDGPUTargetMachine.h>
#include <GCNSubtarget.h>
#include <llvm/CodeGen/MachineFunctionAnalysis.h>
#include <llvm/CodeGen/MachineModuleInfo.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Module.h>

namespace luthier {

unsigned StateValueArraySpecs::getArgumentLaneSize(ScalarValueArgument SA) {
  switch (SA) {
  case DISPATCH_ID:
    return ScalarValueArgumentInfo<DISPATCH_ID>::NumLanes;
  case DISPATCH_PTR:
    return ScalarValueArgumentInfo<DISPATCH_PTR>::NumLanes;
  case QUEUE_PTR:
    return ScalarValueArgumentInfo<QUEUE_PTR>::NumLanes;
  case IMPLICIT_ARG_BUFFER:
    return ScalarValueArgumentInfo<IMPLICIT_ARG_BUFFER>::NumLanes;
  case WORKGROUP_ID_X:
    return ScalarValueArgumentInfo<WORKGROUP_ID_X>::NumLanes;
  case WORKGROUP_ID_Y:
    return ScalarValueArgumentInfo<WORKGROUP_ID_Y>::NumLanes;
  case WORKGROUP_ID_Z:
    return ScalarValueArgumentInfo<WORKGROUP_ID_Z>::NumLanes;
  }
  static_assert(SCALAR_VALUE_ARGUMENT_LAST == WORKGROUP_ID_Z,
                "extend getArgumentLaneSize for new ScalarValueArgument");
  llvm_unreachable("Invalid scalar value argument");
}

bool StateValueArraySpecs::invalidate(Prototype &,
                                      const llvm::PreservedAnalyses &PA,
                                      PrototypeAnalysisManager::Invalidator &) {
  // Because this is read from the inner machine-passes pipeline, model
  // as a stateless outer analysis.
  auto PAC = PA.getChecker<StateValueArraySpecsAnalysis>();
  return !PAC.preservedWhenStateless();
}

llvm::AnalysisKey StateValueArraySpecsAnalysis::Key;

StateValueArraySpecsAnalysis::Result
StateValueArraySpecsAnalysis::run(Prototype &IP,
                                  PrototypeAnalysisManager &IPAM) {
  Result Out;

  llvm::Module &IModule = IP.getInstrumentationModule();
  llvm::Module &TargetModule = IP.getTargetModule();

  llvm::SmallDenseSet<ScalarValueArgument> SAsUsed;

  using SVArgUnderlyingType = std::underlying_type_t<ScalarValueArgument>;

  /// std::make_integer_sequence<T, N + 1> produces [0, N].
  constexpr auto SVArgSequence =
      std::make_integer_sequence<SVArgUnderlyingType,
                                 SCALAR_VALUE_ARGUMENT_LAST + 1>{};

  llvm::ModuleAnalysisManager &TargetMAM =
      IPAM.getResult<TargetModuleAnalysisManagerPrototypeProxy>(IP)
          .getManager();
  bool IsInitialEntryPointKernel =
      TargetMAM.getResult<InitialEntryPointAnalysis>(TargetModule)
          .getInitialEntryPoint()
          .isKernel();
  bool IsFullyDiscovered =
      IPAM.getResult<IPPredicatedLivenessAnalysis>(IP).isFullyDiscovered();

  /// If the initial entry point is not a kernel, or if the callgraph is not
  /// fully discovered, then all lanes must be initialized regardless of them
  /// being used.
  if (!IsInitialEntryPointKernel || !IsFullyDiscovered) {
    for (std::underlying_type_t<ScalarValueArgument> I =
             SCALAR_VALUE_ARGUMENT_FIRST;
         I <= SCALAR_VALUE_ARGUMENT_LAST; ++I)
      SAsUsed.insert(static_cast<ScalarValueArgument>(I));
  } else {
    /// Otherwise we will only report lanes used by the injected payloads
    auto AttributeCheck = [&SAsUsed]<SVArgUnderlyingType SVArg>(
                              const llvm::Function &F) {
      constexpr auto CastedSVArg = static_cast<ScalarValueArgument>(SVArg);
      llvm::StringRef NoAttr = ScalarValueArgumentInfo<CastedSVArg>::NoAttrName;
      if (!F.hasFnAttribute(NoAttr))
        SAsUsed.insert(CastedSVArg);
    };

    for (llvm::Function &F : IModule) {
      if (!F.hasFnAttribute(InjectedPayloadAttribute))
        continue;

      [&]<SVArgUnderlyingType... SVArgs>(
          std::integer_sequence<SVArgUnderlyingType, SVArgs...>) {
        (AttributeCheck.operator()<SVArgs>(F), ...);
      }(SVArgSequence);
    }

    llvm::ModuleAnalysisManager &IMAM =
        IPAM.getResult<IModuleAnalysisManagerPrototypeProxy>(IP).getManager();
    const llvm::TargetMachine &TM [[maybe_unused]] =
        IMAM.getResult<llvm::MachineModuleAnalysis>(IModule)
            .getMMI()
            .getTarget();
    const auto &ST [[maybe_unused]] =
        TM.getSubtarget<llvm::GCNSubtarget>(*IModule.begin());

    uint8_t NextLane = StateValueArraySpecs::StackBufferRsrcStoreLane + 4;

    if (ST.hasFlatScratchEnabled() && !ST.hasArchitectedFlatScratch()) {
      Out.ScratchSpillLane = NextLane;
      NextLane += 2;
      Out.ScratchStoreLane = NextLane;
      NextLane += 2;
    }

    const unsigned WaveSize [[maybe_unused]] = ST.getWavefrontSize();

    /// Assign per-SA lane bases in enum order.
    auto AssignIfUsed = [&]<SVArgUnderlyingType SVArg>() {
      constexpr auto CastedSVArg = static_cast<ScalarValueArgument>(SVArg);
      if (!SAsUsed.contains(CastedSVArg))
        return;
      if (Out.ScalarArguments.contains(CastedSVArg))
        return;
      constexpr uint8_t NumLanes =
          ScalarValueArgumentInfo<CastedSVArg>::NumLanes;
      assert(NextLane + NumLanes <= WaveSize &&
             "Exceeded the number of lanes in a WWM register");
      Out.ScalarArguments.insert({CastedSVArg, NextLane});
      NextLane += NumLanes;
    };

    [&]<SVArgUnderlyingType... SVArgs>(
        std::integer_sequence<SVArgUnderlyingType, SVArgs...>) {
      (AssignIfUsed.operator()<SVArgs>(), ...);
    }(SVArgSequence);

    return Out;
  }
}

} // namespace luthier
