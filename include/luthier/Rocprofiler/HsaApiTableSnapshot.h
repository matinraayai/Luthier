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
/// Defines classes that capture a snapshot of the HSA API table (or its
/// extension tables) when registered with rocprofiler-sdk.
//===----------------------------------------------------------------------===//
#ifndef LUTHIER_ROCPROFILER_HSA_API_TABLE_SNAPSHOT_H
#define LUTHIER_ROCPROFILER_HSA_API_TABLE_SNAPSHOT_H
#include "luthier/HSA/ApiTable.h"
#include "luthier/Rocprofiler/ApiTableRegistrationCallbackProvider.h"
#include "luthier/Rocprofiler/HsaApiTableEnumInfo.h"

namespace luthier::rocprofiler {

/// \brief A class for requesting a snapshot of an HSA API table from \c
/// Provider when it is registered with rocprofiler-sdk
template <typename Provider, typename HsaApiTableType>
  requires std::is_base_of_v<Provider, ApiTableRegistrationCallbackProvider<
                                           Provider, ROCPROFILER_HSA_TABLE>>
class HsaApiTableSnapshot {
  using CallbackType =
      ApiTableRegistrationCallbackProvider<Provider,
                                           ROCPROFILER_HSA_TABLE>::CallbackType;
  /// Callback storage location
  CallbackType CB;
  /// Where the snapshot of the HSA API Table is stored
  HsaApiTableType ApiTable{};

public:
  /// Requests a snapshot of the HSA API table from \c Provider when
  /// it is registered with rocprofiler-sdk
  /// \note Must only be invoked during rocprofiler-sdk's configuration stage
  /// \note \c Provider must be initialized prior to this call otherwise
  /// it will not register the callback with rocprofiler-sdk
  /// \param Err an external \c llvm::Error that will hold any errors
  /// encountered by the constructor
  /// \see rocprofiler_at_intercept_table_registration
  /// \see ApiTableRegistrationCallbackProvider
  explicit HsaApiTableSnapshot(llvm::Error &Err)
      : CB(
            [this](llvm::ArrayRef<::HsaApiTable *> Tables, uint64_t, uint64_t Instance) {
              /// Capture only the first registration
              if (Instance > 0)
                return;
              if (Tables.empty())
                LUTHIER_REPORT_FATAL_ON_ERROR(LUTHIER_MAKE_ROCPROFILER_ERROR(
                    "No tables were passed to the callback"));
              auto &Table = *Tables[0];
              if (Table.version.major_id != HSA_API_TABLE_MAJOR_VERSION) {
                LUTHIER_REPORT_FATAL_ON_ERROR(LUTHIER_MAKE_HSA_ERROR(
                    llvm::formatv("Expected HSA API table major version to be "
                                  "{0}, got {1} "
                                  "instead.",
                                  HSA_API_TABLE_MAJOR_VERSION,
                                  Table.version.major_id)));
              }

              constexpr auto RootAccessor = hsa::ApiTableInfo<
                  HsaApiTableType>::PointerToMemberRootAccessor;
              if (!hsa::apiTableHasEntry<HsaApiTableType>(Table)) {
                LUTHIER_REPORT_FATAL_ON_ERROR(
                    LUTHIER_MAKE_HSA_ERROR(llvm::formatv(
                        "Captured HSA table doesn't support extension {0}",
                        hsa::ApiTableInfo<HsaApiTableType>::Name)));
              }
              /// The entry being within the table's size does not guarantee
              /// the runtime populated the sub-table pointer; an optional
              /// extension the runtime doesn't provide leaves it null.
              if ((Table.*RootAccessor) == nullptr) {
                LUTHIER_REPORT_FATAL_ON_ERROR(
                    LUTHIER_MAKE_HSA_ERROR(llvm::formatv(
                        "Captured HSA table's {0} extension pointer is null",
                        hsa::ApiTableInfo<HsaApiTableType>::Name)));
              }
              ::copyElement(&ApiTable.version,
                            &((Table.*RootAccessor)->version));

              /// Check if the API table copy has been correctly performed by
              /// the copy constructor
              const ApiTableVersion &DestApiTableVersion = ApiTable.version;
              if (DestApiTableVersion.major_id == 0 ||
                  DestApiTableVersion.minor_id == 0) {
                LUTHIER_REPORT_FATAL_ON_ERROR(
                    LUTHIER_MAKE_HSA_ERROR(llvm::formatv(
                        "Failed to correctly copy the HSA {0} extension",
                        hsa::ApiTableInfo<HsaApiTableType>::Name)));
              }
            }) {
    llvm::ErrorAsOutParameter EAO(Err);
    /// Populate the correct API table version in the constructor for the
    /// HSA copy table routine
    ApiTable.version.major_id = hsa::ApiTableInfo<HsaApiTableType>::MajorVer;
    ApiTable.version.step_id = hsa::ApiTableInfo<HsaApiTableType>::StepVer;
    ApiTable.version.minor_id = hsa::ApiTableInfo<HsaApiTableType>::MinorVer;
    Err = Singleton<Provider>::withInstance([&](Provider P) {
      return P.registerCallback(CB);
    });
  };

  /// \returns the API table snapshot
  hsa::ApiTableContainer<HsaApiTableType> getTable() const {
    return hsa::ApiTableContainer(ApiTable);
  }

  ~HsaApiTableSnapshot() = default;
};

/// \brief Similar to \c HsaApiTableSnapshot but instead requests a snapshot
/// of \c hsa_extension_t API table from HSA once the HSA API table has
/// been registered
/// \tparam Provider the \c Singleton which provides the rocprofiler-sdk
/// callback service
/// \tparam ExtensionType enum for the type of extension to be requested from
/// HSA
/// \tparam ExtensionApiTableType type of the table corresponding to that
/// extension; By default, \c hsa::ExtensionApiTableInfo is used to query the
/// latest version of the extension available from the HSA library the tool
/// was compiled against
template <typename Provider, hsa_extension_t ExtensionType,
          typename ExtensionApiTableType =
              typename hsa::ExtensionApiTableInfo<ExtensionType>::TableType>
requires std::is_base_of_v<Provider, ApiTableRegistrationCallbackProvider<
                                         Provider, ROCPROFILER_HSA_TABLE>>
class HsaExtensionTableSnapshot {
  using CallbackType =
    ApiTableRegistrationCallbackProvider<Provider,
                                         ROCPROFILER_HSA_TABLE>::CallbackType;
  /// Callback storage location
  CallbackType CB;
  /// Table's storage
  ExtensionApiTableType ExtensionTable{};

public:
  /// Requests a snapshot of the \c ExtensionType from the HSA library to be
  /// provided once the HSA API table has been captured by rocprofiler-sdk
  /// \note Must only be invoked during rocprofiler-sdk's configuration stage
  /// \note \c Provider must be initialized prior to this call otherwise
  /// it will not register the callback with rocprofiler-sdk
  /// \param Err an external \c llvm::Error that will hold any errors
  /// encountered by the constructor
  /// \see rocprofiler_at_intercept_table_registration
  /// \see ApiTableRegistrationCallbackProvider
  explicit HsaExtensionTableSnapshot(llvm::Error &Err)
      : CB(
            [this](llvm::ArrayRef<::HsaApiTable *> Tables, uint64_t,
                   uint64_t Instance) {
              /// Capture only the first registration
              if (Instance > 0)
                return;
              if (Tables.empty())
                LUTHIER_REPORT_FATAL_ON_ERROR(LUTHIER_MAKE_ROCPROFILER_ERROR(
                    "No tables were passed in the callback"));
              auto &Table = *Tables[0];
              if (Table.version.major_id != HSA_API_TABLE_MAJOR_VERSION) {
                LUTHIER_REPORT_FATAL_ON_ERROR(LUTHIER_MAKE_HSA_ERROR(
                    llvm::formatv("Expected HSA API table major version to be "
                                  "{0}, got {1} "
                                  "instead.",
                                  HSA_API_TABLE_MAJOR_VERSION,
                                  Table.version.major_id)));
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
                      ExtensionType,
                      hsa::ExtensionApiTableInfo<ExtensionType>::MajorVer,
                      sizeof(ExtensionTable), &ExtensionTable),
                  "Failed to get the extension table"));
            }) {
    llvm::ErrorAsOutParameter EAO(Err);

    Err = Singleton<Provider>::withInstance(
        [&](Provider P) { return P.registerCallback(CB); });
  };

  ~HsaExtensionTableSnapshot() = default;

  /// \returns the extension table snapshot
  const ExtensionApiTableType &getTable() const { return ExtensionTable; }
};

} // namespace luthier::rocprofiler

#endif
