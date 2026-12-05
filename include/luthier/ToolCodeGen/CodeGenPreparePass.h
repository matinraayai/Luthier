//===-- CodeGenPreparePass.h ------------------------------------*- C++ -*-===//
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
/// Defines the \c CodeGenPreparePass class.
//===----------------------------------------------------------------------===//
#ifndef LUTHIER_TOOL_CODE_GEN_CODE_GEN_PREPARE_PASS_H
#define LUTHIER_TOOL_CODE_GEN_CODE_GEN_PREPARE_PASS_H
#include "luthier/ToolCodeGen/Prototype.h"
#include <llvm/IR/PassManager.h>

namespace luthier {

class Prototype;

/// \brief A pass scheduled at the very end of the instrumentation module's IR
/// optimization pipeline, in charge of replacing all Luthier intrinsic usages
/// with inline assembly place holders so that \c IntrinsicMIRLoweringPass
/// emits appropriate sequences of MIs in their place after ISEL.
class CodeGenPreparePass
    : public llvm::RequiredPassInfoMixin<CodeGenPreparePass> {

public:
  CodeGenPreparePass() = default;

  llvm::PreservedAnalyses run(llvm::Module &IModule,
                              llvm::ModuleAnalysisManager &IMAM);
};

} // namespace luthier

#endif