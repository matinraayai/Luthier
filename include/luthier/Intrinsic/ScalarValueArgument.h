//===-- ScalarValueArgument.h -----------------------------------*- C++ -*-===//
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
/// Defines \c ScalarValueArgument, a set of implicit argument values
/// preserved in the state value array for use in instrumentation code.
//===----------------------------------------------------------------------===//
#ifndef LUTHIER_INTRINSIC_SCALAR_VALUE_ARGUMENT_H
#define LUTHIER_INTRINSIC_SCALAR_VALUE_ARGUMENT_H
#include <AMDGPUArgumentUsageInfo.h>
#include <cstdint>

namespace luthier {

/// \brief A set of scalar value arguments Luthier's intrinsic lowering
/// mechanism can ensure access to
/// \details These values are only available to the kernel as "arguments"
/// as they come preloaded in SGPRs on the kernel's start. These values can
/// be overwritten the moment they are unused by the original kernel; Which
/// is why to ensure access to these values in instrumentation routines,
/// Luthier must emit a prologue on top of the kernel's original code to
/// save these values in the state value array VGPR to preserve them
enum ScalarValueArgument : uint8_t {
  /// 64-bit Dispatch ID of the kernel
  DISPATCH_ID = 0,
  SCALAR_VALUE_ARGUMENT_FIRST = DISPATCH_ID,
  /// 64-bit address of the dispatch packet of the kernel being executed
  /// TODO: If the original kernel wants the dispatch pointer, we need to
  /// make it point to the **"original"** packet not the instrumented one
  DISPATCH_PTR = 1,
  /// 64-bit address of the HSA queue used to launch the kernel
  QUEUE_PTR = 2,
  /// 64-bit address of the instrumentation implicit argument buffer
  IMPLICIT_ARG_BUFFER = 3,
  /// 32-bit X component of the workgroup ID
  WORKGROUP_ID_X = 4,
  /// 32-bit Y component of the workgroup ID
  WORKGROUP_ID_Y = 5,
  /// 32-bit Z component of the workgroup ID
  WORKGROUP_ID_Z = 6,
  /// Marks the last defined scalar value argument
  SCALAR_VALUE_ARGUMENT_LAST = WORKGROUP_ID_Z
};

template <ScalarValueArgument SA> struct ScalarValueArgumentInfo;

template <> struct ScalarValueArgumentInfo<DISPATCH_ID> {
  static constexpr uint8_t NumLanes = 2;
  static constexpr auto NoAttrName = "amdgpu-no-dispatch-id";
  static constexpr auto PreloadEnumVal =
      llvm::AMDGPUFunctionArgInfo::PreloadedValue::DISPATCH_ID;
};

template <> struct ScalarValueArgumentInfo<DISPATCH_PTR> {
  static constexpr uint8_t NumLanes = 2;
  static constexpr auto NoAttrName = "amdgpu-no-dispatch-ptr";
  static constexpr auto PreloadEnumVal =
      llvm::AMDGPUFunctionArgInfo::PreloadedValue::DISPATCH_PTR;
};

template <> struct ScalarValueArgumentInfo<QUEUE_PTR> {
  static constexpr uint8_t NumLanes = 2;
  static constexpr auto NoAttrName = "amdgpu-no-queue-ptr";
  static constexpr auto PreloadEnumVal =
      llvm::AMDGPUFunctionArgInfo::PreloadedValue::QUEUE_PTR;
};

template <> struct ScalarValueArgumentInfo<IMPLICIT_ARG_BUFFER> {
  static constexpr uint8_t NumLanes = 2;
  static constexpr auto NoAttrName = "amdgpu-no-implicitarg-ptr";
  static constexpr auto PreloadEnumVal =
      llvm::AMDGPUFunctionArgInfo::PreloadedValue::IMPLICIT_ARG_PTR;
};

template <> struct ScalarValueArgumentInfo<WORKGROUP_ID_X> {
  static constexpr uint8_t NumLanes = 1;
  static constexpr auto NoAttrName = "amdgpu-no-workgroup-id-x";
  static constexpr auto PreloadEnumVal =
      llvm::AMDGPUFunctionArgInfo::PreloadedValue::WORKGROUP_ID_X;
};

template <> struct ScalarValueArgumentInfo<WORKGROUP_ID_Y> {
  static constexpr uint8_t NumLanes = 1;
  static constexpr auto NoAttrName = "amdgpu-no-workgroup-id-y";
  static constexpr auto PreloadEnumVal =
      llvm::AMDGPUFunctionArgInfo::PreloadedValue::WORKGROUP_ID_Y;
};

template <> struct ScalarValueArgumentInfo<WORKGROUP_ID_Z> {
  static constexpr uint8_t NumLanes = 1;
  static constexpr auto NoAttrName = "amdgpu-no-workgroup-id-z";
  static constexpr auto PreloadEnumVal =
      llvm::AMDGPUFunctionArgInfo::PreloadedValue::WORKGROUP_ID_Z;
};

template <typename Fn, std::size_t... Is>
void forEachScalarValueArgument(Fn &&F, std::index_sequence<Is...>) {
  (F(std::integral_constant<ScalarValueArgument,
                            static_cast<ScalarValueArgument>(
                                SCALAR_VALUE_ARGUMENT_FIRST + Is)>{}),
   ...);
}

/// Invokes \p F on every \c ScalarValueArgument.
template <typename Fn> void forEachScalarValueArgument(Fn &&F) {
  forEachScalarValueArgument(
      std::forward<Fn>(F),
      std::make_index_sequence<static_cast<std::size_t>(
                                   SCALAR_VALUE_ARGUMENT_LAST) -
                               SCALAR_VALUE_ARGUMENT_FIRST + 1>{});
}

} // namespace luthier

#endif
