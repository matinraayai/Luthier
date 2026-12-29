//===-- DebugInfoDiscoveryPass.h ----------------------------------*-C++-*-===//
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
#ifndef LUTHIER_TOOL_CODE_GEN_DEBUG_INFO_DISCOVERY_PASS_H
#define LUTHIER_TOOL_CODE_GEN_DEBUG_INFO_DISCOVERY_PASS_H
#include "luthier/ToolCodeGen/Prototype.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Support/raw_ostream.h"

namespace luthier {

class DebugInfoDiscoveryPass
    : public llvm::RequiredPassInfoMixin<DebugInfoDiscoveryPass> {
public:
  DebugInfoDiscoveryPass() = default;

  llvm::PreservedAnalyses run(llvm::Module &TargetModule,
                              llvm::ModuleAnalysisManager &MAM);
};

class DebugInfoPrinterPass
    : public llvm::RequiredPassInfoMixin<DebugInfoPrinterPass> {
public:
  explicit DebugInfoPrinterPass(llvm::raw_ostream &OS) : OS(OS) {}

  llvm::PreservedAnalyses run(llvm::Module &TargetModule,
                              llvm::ModuleAnalysisManager &MAM);

private:
  llvm::raw_ostream &OS;
};

} // namespace luthier

#endif
