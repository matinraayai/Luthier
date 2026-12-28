//===-- HsaApiTableWrapperInstaller.h ---------------------------*- C++ -*-===//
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
/// Defines the \c HsaApiTableWrapperInstallerTrait \c Singleton CRTP trait,
/// allowing the derived class to install wrappers inside the HSA API table
/// when HSA registers it with rocprofiler-sdk.
//===----------------------------------------------------------------------===//
#ifndef LUTHIER_ROCPROFILER_HSA_API_TABLE_WRAPPER_INSTALLER_H
#define LUTHIER_ROCPROFILER_HSA_API_TABLE_WRAPPER_INSTALLER_H
#include "luthier/Common/DynamicLibrary.h"
#include "luthier/Common/ErrorCheck.h"
#include "luthier/Common/Singleton.h"
#include "luthier/HSA/ApiTable.h"
#include "luthier/HSA/HsaError.h"
#include "luthier/Rocprofiler/RocprofilerError.h"
#include "luthier/Rocprofiler/RocprofilerLibrary.h"

namespace luthier::rocprofiler {

/// \brief Specifies a single wrapper to install inside the HSA API table, with
/// the wrapped entry specified by the HSA function itself (e.g. \c hsa_init)
/// \tparam HsaFuncV the HSA function to wrap; must have an \c hsa::ApiInfo
/// specialization
/// \tparam StoreV pointer to the variable where the original function entry
/// will be saved before it is overwritten
/// \tparam WrapperV the wrapper function pointer to install in place of the
/// original entry
template <auto HsaFuncV, auto *StoreV, auto WrapperV>
struct HsaFunctionWrapperSpec {
  static constexpr auto HsaFunc = HsaFuncV;
  static constexpr auto *Underlying = StoreV;
  static constexpr auto Wrapper = WrapperV;
};

/// \brief a \c Singleton CRTP trait, allowing the \c Derived to request
/// rocprofiler-sdk to install wrappers inside the HSA API table when it is
/// registered. The wrappers are only installed when \c Derived is initialized
/// to avoid any potential lifetime complications
template <typename Derived> class HsaApiTableWrapperInstallerTrait {

  /// The rocprofiler-sdk library used to request the registration callback
  const DynamicLibrary &RocprofilerLib;

  static llvm::Error
  validateHsaApiTableRegistrationArgs(rocprofiler_intercept_table_t Type,
                                      void **Tables, uint64_t NumTables);

  /// Installs a wrapper for an entry inside the \p Table
  /// \tparam FuncEntry pointer-to-member accessor selecting the function entry
  /// inside \p Table to wrap
  /// \tparam UnderlyingStoreLocation pointer to where the original function
  /// entry will be saved before it is overwritten
  /// \tparam WrapperFunc the wrapper function pointer to install in place of
  /// the original entry
  /// \param Table the root \c ::HsaApiTable; the sub-table containing
  /// \p FuncEntry is determined from <tt>hsa::ApiInfo<FuncEntry>::ApiTable</tt>
  /// \note \p FuncEntry must have an \c hsa::ApiInfo specialization
  /// \note Does nothing if \p Table doesn't contain the sub-table, the
  /// sub-table pointer is null, or the sub-table doesn't contain \p FuncEntry
  template <auto FuncEntry, auto *UnderlyingStoreLocation, auto WrapperFunc>
  static void installWrapperEntry(::HsaApiTable &Table) {
    using HsaApiTableType = hsa::ApiInfo<FuncEntry>::ApiTable;

    /// Do nothing if the HSA API Table doesn't have the \c HsaApiTableType
    /// type inside it
    if (!hsa::apiTableHasEntry<HsaApiTableType>(Table))
      return;

    /// The entry being within the table's size does not guarantee
    /// the runtime populated the sub-table pointer; an optional
    /// extension the runtime doesn't provide leaves it null.
    constexpr auto RootAccessor =
        hsa::ApiTableInfo<HsaApiTableType>::PointerToMemberRootAccessor;
    HsaApiTableType *SubTable = Table.*RootAccessor;
    if (SubTable == nullptr)
      return;

    if (hsa::apiTableHasEntry<FuncEntry>(*SubTable)) {
      *UnderlyingStoreLocation = SubTable->*FuncEntry;
      SubTable->*FuncEntry = WrapperFunc;
    }
  }

  /// \c noexcept API table registration callback used by rocprofiler-sdk to
  /// install the wrappers specified by the \c HsaFunctionWrapperSpecs
  template <typename... HsaFunctionWrapperSpecs>
  static void hsaFunctionWrapperRegistrationCallback(
      rocprofiler_intercept_table_t Type, uint64_t LibVersion,
      uint64_t LibInstance, void **Tables, uint64_t NumTables,
      void *Data) noexcept;

public:
  /// Requests rocprofiler-sdk to install the wrappers specified by the
  /// \c HsaFunctionWrapperSpec list \c WrapperSpecs every time the HSA API
  /// table is registered and \c Derived is initialized
  /// \note Must only be called during rocprofiler-sdk's configuration stage
  /// \see rocprofiler_at_intercept_table_registration
  /// \return \c llvm::Error indicating whether the callback was registered
  /// successfully or not
  template <typename... WrapperSpecs>
  llvm::Error registerWrapperInstallation() {
    return LUTHIER_ROCPROFILER_CALL_ERROR_CHECK(
        RocprofilerLib
            .callFunction<rocprofiler_at_intercept_table_registration>(
                hsaFunctionWrapperRegistrationCallback<WrapperSpecs...>,
                ROCPROFILER_HSA_TABLE, nullptr),
        "Failed to request a callback for the HSA API table initialization "
        "from rocprofiler-sdk");
  }

  /// Constructor
  /// \param RocprofilerLib the rocprofiler-sdk \c DynamicLibrary instance
  /// used for registering callbacks with rocprofiler-sdk
  explicit HsaApiTableWrapperInstallerTrait(
      const DynamicLibrary &RocprofilerLib)
      : RocprofilerLib(RocprofilerLib) {};

  virtual ~HsaApiTableWrapperInstallerTrait() = default;
};

template <typename Derived>
llvm::Error HsaApiTableWrapperInstallerTrait<Derived>::
    validateHsaApiTableRegistrationArgs(rocprofiler_intercept_table_t Type,
                                        void **Tables, uint64_t NumTables) {
  if (NumTables != 1) {
    return LUTHIER_MAKE_ROCPROFILER_ERROR(
        llvm::formatv("Expected rocprofiler to register 1 API table, "
                      "instead got {0}",
                      NumTables));
  }
  if (Type != ROCPROFILER_HSA_TABLE) {
    return LUTHIER_MAKE_ROCPROFILER_ERROR(
        llvm::formatv("Expected to get API table of type {0}, but instead got "
                      "{1}",
                      ROCPROFILER_HSA_TABLE, Type));
  }
  if (!Tables) {
    return LUTHIER_MAKE_ROCPROFILER_ERROR(
        "API tables passed by rocprofiler is nullptr");
  }
  if (!Tables[0]) {
    return LUTHIER_MAKE_ROCPROFILER_ERROR(
        "API table passed by rocprofiler is nullptr");
  }
  return llvm::Error::success();
}

template <typename Derived>
template <typename... HsaFunctionWrapperSpecs>
void HsaApiTableWrapperInstallerTrait<Derived>::
    hsaFunctionWrapperRegistrationCallback(rocprofiler_intercept_table_t Type,
                                           uint64_t, uint64_t, void **Tables,
                                           uint64_t NumTables,
                                           void *) noexcept {
  (void)Singleton<Derived>::withInstance([&](Derived &) {
    LUTHIER_REPORT_FATAL_ON_ERROR(
        validateHsaApiTableRegistrationArgs(Type, Tables, NumTables));

    auto &Table = *reinterpret_cast<::HsaApiTable **>(Tables)[0];

    (installWrapperEntry<hsa::ApiInfo<HsaFunctionWrapperSpecs::HsaFunc>::
                             ApiTablePointerToMember,
                         HsaFunctionWrapperSpecs::Underlying,
                         HsaFunctionWrapperSpecs::Wrapper>(Table),
     ...);
  });
}

} // namespace luthier::rocprofiler

#endif
