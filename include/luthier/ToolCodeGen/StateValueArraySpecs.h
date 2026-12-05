//===-- StateValueArraySpecs.h ----------------------------------*- C++ -*-===//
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
/// Defines the \c StateValueArraySpecs class describing the SVA lane layout
/// used across all functions inside an instrumentation module, and the
/// associated \c StateValueArraySpecsAnalysis that computes it given an
/// instrumentation module.
//===----------------------------------------------------------------------===//
#ifndef LUTHIER_TOOL_CODE_GEN_STATE_VALUE_ARRAY_SPECS_H
#define LUTHIER_TOOL_CODE_GEN_STATE_VALUE_ARRAY_SPECS_H
#include "luthier/Intrinsic/IntrinsicProcessor.h"
#include "luthier/ToolCodeGen/Prototype.h"
#include <llvm/IR/PassManager.h>

namespace llvm {
class GCNSubtarget;
} // namespace llvm

namespace luthier {

class StateValueArraySpecsAnalysis;

/// \brief Analysis result of \c StateValueArraySpecsAnalysis. Describes
/// the SVA WWM register lane specifications used by all injected payloads of
/// an instrumentation module.
class StateValueArraySpecs {
  /// Lane index for spilling the app SGPR clobbering the stack pointer of
  /// the injected payload. Always reserved.
  static constexpr uint8_t StackPointerRegSpillLane{0};

  /// Lane index for spilling the app SGPR clobbering the frame pointer of
  /// the injected payload. Always reserved.
  static constexpr uint8_t FramePointerRegSpillLane{1};

  /// Starting lane index for spilling the app's \c EXEC mask. Always reserved.
  static constexpr uint8_t ExecMaskSpillLane{2};

  /// Starting lane index for spilling SGPRs clobbering the instrumentation
  /// stack V#. Always reserved.
  static constexpr uint8_t StackBufferRsrcSpillLane{4};

  /// Starting lane index for storing the instrumentation stack V#. Always
  /// reserved.
  static constexpr uint8_t StackBufferRsrcStoreLane{8};

  /// Starting lane index for spilling the flat scratch register. Only reserved
  /// if the target has an absolute flat scratch.
  std::optional<uint8_t> ScratchSpillLane{std::nullopt};

  /// Starting lane index for storing the global scratch base address of the
  /// current wavefront. Only reserved if the target has an absolute flat
  /// scratch.
  std::optional<uint8_t> ScratchStoreLane{std::nullopt};

  llvm::DenseMap<ScalarValueArgument, uint8_t> ScalarArguments{};

  friend class StateValueArraySpecsAnalysis;

public:
  StateValueArraySpecs() = default;

  [[nodiscard]] static constexpr uint8_t getStackPointerRegSpillLane() {
    return StackPointerRegSpillLane;
  }

  [[nodiscard]] static constexpr uint8_t getFramePointerRegSpillLane() {
    return FramePointerRegSpillLane;
  }

  [[nodiscard]] static constexpr uint8_t getExecMaskSpillLane() {
    return ExecMaskSpillLane;
  }

  [[nodiscard]] static uint8_t getRsrcBufferSpillLane() {
    return StackBufferRsrcSpillLane;
  }

  [[nodiscard]] static uint8_t getBufferRsrcStoreLane() {
    return StackBufferRsrcStoreLane;
  }

  [[nodiscard]] std::optional<uint8_t> getScratchSpillLane() const {
    return ScratchSpillLane;
  }

  [[nodiscard]] std::optional<uint8_t> getScratchStoreLane() const {
    return ScratchStoreLane;
  }

  using const_argument_lane_iterator =
      decltype(ScalarArguments)::const_iterator;

  [[nodiscard]] const_argument_lane_iterator argument_lane_begin() const {
    return ScalarArguments.begin();
  }

  [[nodiscard]] const_argument_lane_iterator argument_lane_end() const {
    return ScalarArguments.end();
  }

  [[nodiscard]] unsigned argument_lane_size() const {
    return ScalarArguments.size();
  }

  [[nodiscard]] bool argument_lane_contains(ScalarValueArgument SA) const {
    return ScalarArguments.contains(SA);
  }

  [[nodiscard]] const_argument_lane_iterator
  findArgumentLane(ScalarValueArgument SA) const {
    return ScalarArguments.find(SA);
  }

  static unsigned getArgumentLaneSize(ScalarValueArgument SA);

  bool invalidate(Prototype &, const llvm::PreservedAnalyses &PA,
                  PrototypeAnalysisManager::Invalidator &);
};

/// \brief Prototype-level analysis producing the \c StateValueArraySpecs
/// used by the instrumentation module.
class StateValueArraySpecsAnalysis
    : public llvm::AnalysisInfoMixin<StateValueArraySpecsAnalysis> {
  friend llvm::AnalysisInfoMixin<StateValueArraySpecsAnalysis>;

  static llvm::AnalysisKey Key;

public:
  StateValueArraySpecsAnalysis() = default;

  using Result = StateValueArraySpecs;

  Result run(Prototype &IP, PrototypeAnalysisManager &IPAM);
};

} // namespace luthier

#endif
