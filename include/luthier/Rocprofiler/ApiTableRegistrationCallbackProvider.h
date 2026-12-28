//===-- ApiTableRegistrationCallbackProvider.h -------------------*- C++-*-===//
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
/// Defines the \c ApiTableRegistrationCallbackProvider \c Singleton CRTP trait,
/// allowing the derived class to safely manage its API table registration
/// callbacks with rocprofiler-sdk.
//===----------------------------------------------------------------------===//
#ifndef LUTHIER_ROCPROFILER_API_TABLE_REGISTRATION_CALLBACK_PROVIDER_H
#define LUTHIER_ROCPROFILER_API_TABLE_REGISTRATION_CALLBACK_PROVIDER_H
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
/// a callback from rocprofiler-sdk when an Api table is registered. The
/// callback is only invoked when \c Derived is initialized to avoid any
/// potential lifetime complications
template <typename Derived> class ApiTableRegistrationCallbackProvider {

  /// The rocprofiler-sdk library used to request the registration callback
  const DynamicLibrary &RocprofilerLib;

  static llvm::Error
  validateHsaApiTableRegistrationArgs(rocprofiler_intercept_table_t Type,
                                      void **Tables, uint64_t NumTables);

  /// Same as <tt>installWrapperEntry(HsaApiTableType &, FuncType
  /// HsaApiTableType::*, FuncType &, FuncType)</tt> but with the entry, the
  /// underlying store location, and the wrapper passed as template arguments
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

  /// \c noexcept API table registration callback used by rocprofiler-sdk to
  /// capture a snapshot of the \c HsaApiTableType sub-table of the registered
  /// \c ::HsaApiTable into the \c HsaApiTableType pointed to by \p Data
  /// \note Only the first registration (i.e. \p LibInstance of zero) is
  /// captured
  template <typename HsaApiTableType>
  static void hsaApiTableSnapshotCallback(rocprofiler_intercept_table_t Type,
                                          uint64_t LibVersion,
                                          uint64_t LibInstance, void **Tables,
                                          uint64_t NumTables,
                                          void *Data) noexcept;

  /// \c noexcept API table registration callback used by rocprofiler-sdk to
  /// request a snapshot of the \c ExtensionType extension table from HSA
  /// into the \c ExtensionApiTableType pointed to by \p Data
  /// \note Only the first registration (i.e. \p LibInstance of zero) is
  /// captured
  template <hsa_extension_t ExtensionType, typename ExtensionApiTableType>
  static void hsaExtensionTableSnapshotCallback(
      rocprofiler_intercept_table_t Type, uint64_t LibVersion,
      uint64_t LibInstance, void **Tables, uint64_t NumTables,
      void *Data) noexcept;

public:
  /// Requests rocprofiler-sdk to capture a snapshot of the \c HsaApiTableType
  /// sub-table into \p ApiTable once the HSA API table is registered and
  /// \c Derived is initialized
  /// \note \p ApiTable must remain valid while \c Derived is initialized
  /// \note Must only be called during rocprofiler-sdk's configuration stage
  /// \see rocprofiler_at_intercept_table_registration
  /// \return \c llvm::Error indicating whether the callback was registered
  /// successfully or not
  template <typename HsaApiTableType>
  llvm::Error registerHsaApiTableSnapshot(HsaApiTableType &ApiTable) {
    /// Populate the correct API table version for the HSA copy table routine
    ApiTable.version.major_id = hsa::ApiTableInfo<HsaApiTableType>::MajorVer;
    ApiTable.version.step_id = hsa::ApiTableInfo<HsaApiTableType>::StepVer;
    ApiTable.version.minor_id = hsa::ApiTableInfo<HsaApiTableType>::MinorVer;
    return LUTHIER_ROCPROFILER_CALL_ERROR_CHECK(
        RocprofilerLib
            .callFunction<rocprofiler_at_intercept_table_registration>(
                hsaApiTableSnapshotCallback<HsaApiTableType>,
                ROCPROFILER_HSA_TABLE, &ApiTable),
        "Failed to request a callback for the HSA API table initialization "
        "from rocprofiler-sdk");
  }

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

  /// Requests rocprofiler-sdk to capture a snapshot of the \c ExtensionType
  /// extension table from HSA into \p ExtensionTable once the HSA API table is
  /// registered and \c Derived is initialized
  /// \tparam ExtensionType enum for the type of extension to be requested from
  /// HSA
  /// \tparam ExtensionApiTableType type of the table corresponding to that
  /// extension; By default, \c hsa::ExtensionApiTableInfo is used to query the
  /// latest version of the extension available from the HSA library the tool
  /// was compiled against
  /// \note \p ExtensionTable must remain valid while \c Derived is
  /// initialized
  /// \note Must only be called during rocprofiler-sdk's configuration stage
  /// \see rocprofiler_at_intercept_table_registration
  /// \return \c llvm::Error indicating whether the callback was registered
  /// successfully or not
  template <hsa_extension_t ExtensionType,
            typename ExtensionApiTableType =
                hsa::ExtensionApiTableInfo<ExtensionType>::TableType>
  llvm::Error
  registerHsaExtensionTableSnapshot(ExtensionApiTableType &ExtensionTable) {
    return LUTHIER_ROCPROFILER_CALL_ERROR_CHECK(
        RocprofilerLib
            .callFunction<rocprofiler_at_intercept_table_registration>(
                hsaExtensionTableSnapshotCallback<ExtensionType,
                                                  ExtensionApiTableType>,
                ROCPROFILER_HSA_TABLE, &ExtensionTable),
        "Failed to request a callback for the HSA API table initialization "
        "from rocprofiler-sdk");
  }

  /// Constructor
  /// \param RocprofilerLib the rocprofiler-sdk \c DynamicLibrary instance
  /// used for registering callbacks with rocprofiler-sdk
  explicit ApiTableRegistrationCallbackProvider(
      const DynamicLibrary &RocprofilerLib)
      : RocprofilerLib(RocprofilerLib) {};

  virtual ~ApiTableRegistrationCallbackProvider() = default;
};

template <typename Derived>
llvm::Error ApiTableRegistrationCallbackProvider<Derived>::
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
void ApiTableRegistrationCallbackProvider<Derived>::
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

template <typename Derived>
template <typename HsaApiTableType>
void ApiTableRegistrationCallbackProvider<Derived>::hsaApiTableSnapshotCallback(
    rocprofiler_intercept_table_t Type, uint64_t, uint64_t LibInstance,
    void **Tables, uint64_t NumTables, void *Data) noexcept {
  (void)Singleton<Derived>::withInstance([&](Derived &) {
    /// Capture only the first registration
    if (LibInstance > 0)
      return;
    LUTHIER_REPORT_FATAL_ON_ERROR(
        validateHsaApiTableRegistrationArgs(Type, Tables, NumTables));

    auto &Table = *reinterpret_cast<::HsaApiTable **>(Tables)[0];
    auto &ApiTable = *static_cast<HsaApiTableType *>(Data);

    if (Table.version.major_id != HSA_API_TABLE_MAJOR_VERSION) {
      LUTHIER_REPORT_FATAL_ON_ERROR(LUTHIER_MAKE_HSA_ERROR(llvm::formatv(
          "Expected HSA API table major version to be {0}, got {1} instead.",
          HSA_API_TABLE_MAJOR_VERSION, Table.version.major_id)));
    }

    constexpr auto RootAccessor =
        hsa::ApiTableInfo<HsaApiTableType>::PointerToMemberRootAccessor;
    if (!hsa::apiTableHasEntry<HsaApiTableType>(Table)) {
      LUTHIER_REPORT_FATAL_ON_ERROR(LUTHIER_MAKE_HSA_ERROR(
          llvm::formatv("Captured HSA table doesn't support extension {0}",
                        hsa::ApiTableInfo<HsaApiTableType>::Name)));
    }
    /// The entry being within the table's size does not guarantee
    /// the runtime populated the sub-table pointer; an optional
    /// extension the runtime doesn't provide leaves it null.
    if ((Table.*RootAccessor) == nullptr) {
      LUTHIER_REPORT_FATAL_ON_ERROR(LUTHIER_MAKE_HSA_ERROR(
          llvm::formatv("Captured HSA table's {0} extension pointer is null",
                        hsa::ApiTableInfo<HsaApiTableType>::Name)));
    }
    ::copyElement(&ApiTable.version, &((Table.*RootAccessor)->version));

    /// Check if the API table copy has been correctly performed by
    /// the copy routine
    const ApiTableVersion &DestApiTableVersion = ApiTable.version;
    if (DestApiTableVersion.major_id == 0 ||
        DestApiTableVersion.minor_id == 0) {
      LUTHIER_REPORT_FATAL_ON_ERROR(LUTHIER_MAKE_HSA_ERROR(
          llvm::formatv("Failed to correctly copy the HSA {0} extension",
                        hsa::ApiTableInfo<HsaApiTableType>::Name)));
    }
  });
}

template <typename Derived>
template <hsa_extension_t ExtensionType, typename ExtensionApiTableType>
void ApiTableRegistrationCallbackProvider<Derived>::
    hsaExtensionTableSnapshotCallback(rocprofiler_intercept_table_t Type,
                                      uint64_t, uint64_t LibInstance,
                                      void **Tables, uint64_t NumTables,
                                      void *Data) noexcept {
  (void)Singleton<Derived>::withInstance([&](Derived &) {
    /// Capture only the first registration
    if (LibInstance > 0)
      return;
    LUTHIER_REPORT_FATAL_ON_ERROR(
        validateHsaApiTableRegistrationArgs(Type, Tables, NumTables));

    auto &Table = *reinterpret_cast<::HsaApiTable **>(Tables)[0];
    auto &ExtensionTable = *static_cast<ExtensionApiTableType *>(Data);

    if (Table.version.major_id != HSA_API_TABLE_MAJOR_VERSION) {
      LUTHIER_REPORT_FATAL_ON_ERROR(LUTHIER_MAKE_HSA_ERROR(llvm::formatv(
          "Expected HSA API table major version to be {0}, got {1} instead.",
          HSA_API_TABLE_MAJOR_VERSION, Table.version.major_id)));
    }
    if (!hsa::apiTableHasEntry<::CoreApiTable>(Table)) {
      LUTHIER_REPORT_FATAL_ON_ERROR(LUTHIER_MAKE_HSA_ERROR(
          "Captured HSA table doesn't support the core extension"));
    }
    /// The entry being within the table's size does not guarantee
    /// the runtime populated the core pointer.
    if (Table.core_ == nullptr) {
      LUTHIER_REPORT_FATAL_ON_ERROR(LUTHIER_MAKE_HSA_ERROR(
          "Captured HSA table's core extension pointer is null"));
    }
    if (!hsa::apiTableHasEntry<
            &::CoreApiTable::hsa_system_get_major_extension_table_fn>(
            *Table.core_)) {
      LUTHIER_REPORT_FATAL_ON_ERROR(LUTHIER_MAKE_HSA_ERROR(
          "Captured HSA API table doesn't have "
          "hsa_system_get_major_extension_table function"));
    }
    LUTHIER_REPORT_FATAL_ON_ERROR(LUTHIER_HSA_CALL_ERROR_CHECK(
        Table.core_->hsa_system_get_major_extension_table_fn(
            ExtensionType, hsa::ExtensionApiTableInfo<ExtensionType>::MajorVer,
            sizeof(ExtensionTable), &ExtensionTable),
        "Failed to get the extension table"));
  });
}

} // namespace luthier::rocprofiler

#endif