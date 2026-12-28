//===-- HsaApiTableSnapshot.h -----------------------------------*- C++ -*-===//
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
/// Defines \c Singleton CRTP traits that capture a snapshot of an HSA API
/// table (or of an HSA extension table) when HSA registers its API table with
/// rocprofiler-sdk.
//===----------------------------------------------------------------------===//
#ifndef LUTHIER_ROCPROFILER_HSA_API_TABLE_SNAPSHOT_H
#define LUTHIER_ROCPROFILER_HSA_API_TABLE_SNAPSHOT_H
#include "luthier/Common/DynamicLibrary.h"
#include "luthier/Common/ErrorCheck.h"
#include "luthier/Common/Singleton.h"
#include "luthier/HSA/ApiTable.h"
#include "luthier/HSA/HsaError.h"
#include "luthier/Rocprofiler/RocprofilerError.h"
#include "luthier/Rocprofiler/RocprofilerLibrary.h"

namespace luthier::rocprofiler {

/// \brief a \c Singleton CRTP trait, which captures a snapshot of the
/// \c HsaApiTableType sub-table of the HSA API table into inline static
/// storage the first time HSA registers its API table with rocprofiler-sdk
/// \details The snapshot is only captured when \c Derived is initialized to
/// avoid any potential lifetime complications. As the storage is static, the
/// snapshot can be referenced (but not used) before it is captured
/// \tparam HsaApiTableType the sub-table of the \c ::HsaApiTable to capture
template <typename Derived, typename HsaApiTableType>
class HsaApiTableSnapshotTrait {

  /// Storage for the captured snapshot
  inline static HsaApiTableType Snapshot{};

  static llvm::Error
  validateHsaApiTableRegistrationArgs(rocprofiler_intercept_table_t Type,
                                      void **Tables, uint64_t NumTables);

  /// \c noexcept API table registration callback used by rocprofiler-sdk to
  /// capture a snapshot of the \c HsaApiTableType sub-table of the registered
  /// \c ::HsaApiTable into \c Snapshot
  /// \note Only the first registration (i.e. \p LibInstance of zero) is
  /// captured
  static void hsaApiTableSnapshotCallback(rocprofiler_intercept_table_t Type,
                                          uint64_t LibVersion,
                                          uint64_t LibInstance, void **Tables,
                                          uint64_t NumTables,
                                          void *Data) noexcept;

public:
  /// \return an \c hsa::ApiTableContainer wrapping the captured snapshot
  static hsa::ApiTableContainer<HsaApiTableType> getSnapshot() {
    return hsa::ApiTableContainer<HsaApiTableType>(Snapshot);
  }

  /// Constructor; Requests rocprofiler-sdk to capture the snapshot once the
  /// HSA API table is registered
  /// \note Must only be invoked during rocprofiler-sdk's configuration stage
  /// \param RocprofilerLib the rocprofiler-sdk \c DynamicLibrary instance
  /// used for registering callbacks with rocprofiler-sdk
  /// \param Err an external \c llvm::Error that will hold any errors
  /// encountered by the constructor
  /// \see rocprofiler_at_intercept_table_registration
  HsaApiTableSnapshotTrait(const DynamicLibrary &RocprofilerLib,
                           llvm::Error &Err) {
    llvm::ErrorAsOutParameter EAO(Err);
    /// Populate the correct API table version for the HSA copy table routine
    Snapshot.version.major_id = hsa::ApiTableInfo<HsaApiTableType>::MajorVer;
    Snapshot.version.step_id = hsa::ApiTableInfo<HsaApiTableType>::StepVer;
    Snapshot.version.minor_id = hsa::ApiTableInfo<HsaApiTableType>::MinorVer;
    Err = LUTHIER_ROCPROFILER_CALL_ERROR_CHECK(
        RocprofilerLib
            .callFunction<rocprofiler_at_intercept_table_registration>(
                hsaApiTableSnapshotCallback, ROCPROFILER_HSA_TABLE, nullptr),
        "Failed to request a callback for the HSA API table initialization "
        "from rocprofiler-sdk");
  }

  virtual ~HsaApiTableSnapshotTrait() = default;
};

template <typename Derived, typename HsaApiTableType>
llvm::Error HsaApiTableSnapshotTrait<Derived, HsaApiTableType>::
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

template <typename Derived, typename HsaApiTableType>
void HsaApiTableSnapshotTrait<Derived, HsaApiTableType>::
    hsaApiTableSnapshotCallback(rocprofiler_intercept_table_t Type, uint64_t,
                                uint64_t LibInstance, void **Tables,
                                uint64_t NumTables, void *) noexcept {
  (void)Singleton<Derived>::withInstance([&](Derived &) {
    /// Capture only the first registration
    if (LibInstance > 0)
      return;
    LUTHIER_REPORT_FATAL_ON_ERROR(
        validateHsaApiTableRegistrationArgs(Type, Tables, NumTables));

    auto &Table = *reinterpret_cast<::HsaApiTable **>(Tables)[0];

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
    ::copyElement(&Snapshot.version, &((Table.*RootAccessor)->version));

    /// Check if the API table copy has been correctly performed by
    /// the copy routine
    const ApiTableVersion &DestApiTableVersion = Snapshot.version;
    if (DestApiTableVersion.major_id == 0 ||
        DestApiTableVersion.minor_id == 0) {
      LUTHIER_REPORT_FATAL_ON_ERROR(LUTHIER_MAKE_HSA_ERROR(
          llvm::formatv("Failed to correctly copy the HSA {0} extension",
                        hsa::ApiTableInfo<HsaApiTableType>::Name)));
    }
  });
}

/// \brief a \c Singleton CRTP trait, which requests a snapshot of the
/// \c ExtensionType extension table from HSA into inline static storage the
/// first time HSA registers its API table with rocprofiler-sdk
/// \details The snapshot is only captured when \c Derived is initialized to
/// avoid any potential lifetime complications. As the storage is static, the
/// snapshot can be referenced (but not used) before it is captured
/// \tparam ExtensionType enum for the type of extension to be requested from
/// HSA
/// \tparam ExtensionApiTableType type of the table corresponding to that
/// extension; By default, \c hsa::ExtensionApiTableInfo is used to query the
/// latest version of the extension available from the HSA library the tool
/// was compiled against
template <typename Derived, hsa_extension_t ExtensionType,
          typename ExtensionApiTableType =
              hsa::ExtensionApiTableInfo<ExtensionType>::TableType>
class HsaExtensionTableSnapshotTrait {

  /// Storage for the captured snapshot
  inline static ExtensionApiTableType Snapshot{};

  static llvm::Error
  validateHsaApiTableRegistrationArgs(rocprofiler_intercept_table_t Type,
                                      void **Tables, uint64_t NumTables);

  /// \c noexcept API table registration callback used by rocprofiler-sdk to
  /// request a snapshot of the \c ExtensionType extension table from HSA into
  /// \c Snapshot
  /// \note Only the first registration (i.e. \p LibInstance of zero) is
  /// captured
  static void hsaExtensionTableSnapshotCallback(
      rocprofiler_intercept_table_t Type, uint64_t LibVersion,
      uint64_t LibInstance, void **Tables, uint64_t NumTables,
      void *Data) noexcept;

public:
  /// \return the captured extension table snapshot
  static const ExtensionApiTableType &getSnapshot() { return Snapshot; }

  /// Constructor; Requests rocprofiler-sdk to request the snapshot from HSA
  /// once the HSA API table is registered
  /// \note Must only be invoked during rocprofiler-sdk's configuration stage
  /// \param RocprofilerLib the rocprofiler-sdk \c DynamicLibrary instance
  /// used for registering callbacks with rocprofiler-sdk
  /// \param Err an external \c llvm::Error that will hold any errors
  /// encountered by the constructor
  /// \see rocprofiler_at_intercept_table_registration
  HsaExtensionTableSnapshotTrait(const DynamicLibrary &RocprofilerLib,
                                 llvm::Error &Err) {
    llvm::ErrorAsOutParameter EAO(Err);
    Err = LUTHIER_ROCPROFILER_CALL_ERROR_CHECK(
        RocprofilerLib
            .callFunction<rocprofiler_at_intercept_table_registration>(
                hsaExtensionTableSnapshotCallback, ROCPROFILER_HSA_TABLE,
                nullptr),
        "Failed to request a callback for the HSA API table initialization "
        "from rocprofiler-sdk");
  }

  virtual ~HsaExtensionTableSnapshotTrait() = default;
};

template <typename Derived, hsa_extension_t ExtensionType,
          typename ExtensionApiTableType>
llvm::Error
HsaExtensionTableSnapshotTrait<Derived, ExtensionType, ExtensionApiTableType>::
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

template <typename Derived, hsa_extension_t ExtensionType,
          typename ExtensionApiTableType>
void HsaExtensionTableSnapshotTrait<Derived, ExtensionType,
                                    ExtensionApiTableType>::
    hsaExtensionTableSnapshotCallback(rocprofiler_intercept_table_t Type,
                                      uint64_t, uint64_t LibInstance,
                                      void **Tables, uint64_t NumTables,
                                      void *) noexcept {
  (void)Singleton<Derived>::withInstance([&](Derived &) {
    /// Capture only the first registration
    if (LibInstance > 0)
      return;
    LUTHIER_REPORT_FATAL_ON_ERROR(
        validateHsaApiTableRegistrationArgs(Type, Tables, NumTables));

    auto &Table = *reinterpret_cast<::HsaApiTable **>(Tables)[0];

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
            sizeof(Snapshot), &Snapshot),
        "Failed to get the extension table"));
  });
}

} // namespace luthier::rocprofiler

#endif
