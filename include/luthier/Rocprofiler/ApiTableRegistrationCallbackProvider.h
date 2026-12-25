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
#include "luthier/Rocprofiler/ApiTableEnumInfo.h"
#include "luthier/Rocprofiler/RocprofilerError.h"
#include "luthier/Rocprofiler/RocprofilerLibrary.h"
#include <type_traits>

namespace luthier::rocprofiler {

/// \brief a \c Singleton CRTP trait, allowing the \c Derived to request
/// a callback from rocprofiler-sdk when an Api table is registered. The
/// callback is only invoked when \c Derived is initialized to avoid any
/// potential lifetime complications
template <typename Derived, rocprofiler_intercept_table_t TableType>
  requires std::is_base_of_v<Derived, Singleton<Derived>>
class ApiTableRegistrationCallbackProvider {
public:
  using CallbackType = std::function<void(
      llvm::ArrayRef<typename ApiTableEnumInfo<TableType>::ApiTableType *>
          Tables,
      uint64_t LibVersion, uint64_t LibInstance)>;

protected:
  /// The rocprofiler-sdk library used to request the registration callback
  const DynamicLibrary &RocprofilerLib;

  /// \c noexcept API table registration callback used by rocprofiler-sdk
  static void apiRegistrationCallback(rocprofiler_intercept_table_t Type,
                                      uint64_t LibVersion, uint64_t LibInstance,
                                      void **Tables, uint64_t NumTables,
                                      void *Data) noexcept;
public:
  /// Registers the \p CB to be invoked by rocprofiler-sdk when the API
  /// table is registered and \c Derived is initialized
  /// \note The \p CB reference must remain valid while \c Derived is
  /// initialized and waiting for API registration
  /// \see rocprofiler_at_intercept_table_registration
  /// \return \c llvm::Error indicating whether the callback was registered
  /// successfully or not
  llvm::Error registerCallback(const CallbackType &CB) {
    return LUTHIER_ROCPROFILER_CALL_ERROR_CHECK(
        RocprofilerLib
            .callFunction<rocprofiler_at_intercept_table_registration>(
                apiRegistrationCallback, TableType, &CB),
        llvm::formatv("Failed to request a callback on {0} API table "
                      "initialization from "
                      "rocprofiler-sdk",
                      ApiTableEnumInfo<TableType>::ApiTableName));
  }

  /// Constructor
  /// \param RocprofilerLib the rocprofiler-sdk \c DynamicLibrary instance
  /// used for registering callbacks with rocprofiler-sdk
  explicit ApiTableRegistrationCallbackProvider(
      const DynamicLibrary &RocprofilerLib)
      : RocprofilerLib(RocprofilerLib) {};

  virtual ~ApiTableRegistrationCallbackProvider() = default;
};

template <typename Derived, rocprofiler_intercept_table_t TableType>
  requires std::is_base_of_v<Derived, Singleton<Derived>>
void ApiTableRegistrationCallbackProvider<Derived, TableType>::
    apiRegistrationCallback(rocprofiler_intercept_table_t Type,
                            uint64_t LibVersion, uint64_t LibInstance,
                            void **Tables, uint64_t NumTables,
                            void *Data) noexcept {
  (void)Singleton<Derived>::withInstance([&](Derived &) {
    if (NumTables != ApiTableEnumInfo<TableType>::NumApiTables) {
      LUTHIER_REPORT_FATAL_ON_ERROR(LUTHIER_MAKE_ROCPROFILER_ERROR(
          llvm::formatv("Expected rocprofiler to register {0} API table(s), "
                        "instead got {1}",
                        ApiTableEnumInfo<TableType>::NumApiTables, NumTables)));
    }
    if (Type != TableType) {
      LUTHIER_REPORT_FATAL_ON_ERROR(
          LUTHIER_MAKE_ROCPROFILER_ERROR(llvm::formatv(
              "Expected to get API table of type {0}, but instead got "
              "{1}",
              TableType, Type)));
    }
    if (Tables == nullptr) {
      LUTHIER_REPORT_FATAL_ON_ERROR(LUTHIER_MAKE_ROCPROFILER_ERROR(
          "API tables passed by rocprofiler is nullptr"));
    }

    llvm::ArrayRef TablesAsArrayRef(
        reinterpret_cast<ApiTableEnumInfo<TableType>::ApiTableType **>(
            Tables),
        NumTables);

    for (const auto *Table : TablesAsArrayRef) {
      if (!Table) {
        LUTHIER_REPORT_FATAL_ON_ERROR(LUTHIER_MAKE_ROCPROFILER_ERROR(
            "API table passed by rocprofiler is nullptr"));
      }
    }

    *static_cast<CallbackType *>(Data)(TablesAsArrayRef, LibVersion,
                                       LibInstance);
  });
}

} // namespace luthier::rocprofiler

#endif