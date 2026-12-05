//===-- CodeGenPreparePass.cpp --------------------------------------------===//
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
/// Implements the \c CodeGenPreparePass class.
//===----------------------------------------------------------------------===//
#include "luthier/ToolCodeGen/CodeGenPreparePass.h"
#include "luthier/Common/ErrorCheck.h"
#include "luthier/Common/GenericLuthierError.h"
#include "luthier/Intrinsic/IntrinsicProcessor.h"
#include "luthier/Intrinsic/ReadReg.h"
#include "luthier/Intrinsic/ReadSVA.h"
#include "luthier/Intrinsic/ScalarValueArgument.h"
#include "luthier/Intrinsic/WriteReg.h"
#include "luthier/LLVM/streams.h"
#include "luthier/ToolCodeGen/FunctionAnnotations.h"
#include "luthier/ToolCodeGen/IntrinsicProcessorsAnalysis.h"
#include "luthier/ToolCodeGen/PrototypeCallGraph.h"
#include <llvm/ADT/Twine.h>
#include <llvm/CodeGen/MachineModuleInfo.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/Support/FormatVariadic.h>
#include <llvm/Support/ScopedPrinter.h>
#include <sstream>

#undef DEBUG_TYPE

#define DEBUG_TYPE "luthier-code-gen-prepare"

namespace luthier {
llvm::PreservedAnalyses CodeGenPreparePass::run(Prototype &Prototype,
                                                PrototypeAnalysisManager &PAM) {

  LLVM_DEBUG(luthier::dbgs() << "=== CodeGenPrepare: prototype '"
                             << Prototype.getName() << "' ===\n");

  llvm::Module &IModule = Prototype.getInstrumentationModule();

  llvm::ModuleAnalysisManager &IMAM =
      PAM.getResult<IModuleAnalysisManagerPrototypeProxy>(Prototype)
          .getManager();

  const auto &IntrinsicsProcessors =
      IMAM.getResult<IntrinsicsProcessorsAnalysis>(IModule);

  auto &TM = reinterpret_cast<const llvm::GCNTargetMachine &>(
      IMAM.getResult<llvm::MachineModuleAnalysis>(IModule).getMMI().getTarget());

  llvm::SmallVector<llvm::Function *, 4> InjectedPayloads;

  // Iterate over all functions and find the ones marked as a Luthier
  // intrinsic. Early increment since we remove the intrinsic function once
  // we have processed all its users.
  for (auto &F : llvm::make_early_inc_range(IModule)) {
    if (F.hasFnAttribute(InjectedPayloadAttribute)) {
      InjectedPayloads.push_back(&F);
    } else if (F.hasFnAttribute(IntrinsicAttribute)) {
      // Find the processor for this intrinsic
      auto IntrinsicName =
          F.getFnAttribute(IntrinsicAttribute).getValueAsString();

      // Built processors not registered with the intrinsic processor
      IntrinsicIRProcessorFunc IRProcessor;
      if (IntrinsicName == "luthier::readReg") {
        IRProcessor = readRegIRProcessor;
      } else if (IntrinsicName == "luthier::writeReg") {
        IRProcessor = writeRegIRProcessor;
      } else if (IntrinsicName == "luthier::readSVA") {
        IRProcessor = readSVAIRProcessor;
      } else {
        // Every other intrinsic in the registry
        std::optional<IntrinsicProcessor> Processor =
            IntrinsicsProcessors.getProcessorIfRegistered(IntrinsicName);
        if (!Processor.has_value()) {
          IModule.getContext().emitError(
              llvm::toString(LUTHIER_MAKE_GENERIC_ERROR(llvm::formatv(
                  "Intrinsic {0} is not registered", IntrinsicName))));
          return llvm::PreservedAnalyses::all();
        }
        IRProcessor = Processor->IRProcessor;
      }

      LLVM_DEBUG({
        luthier::dbgs() << "\n--- Intrinsic '" << IntrinsicName << "' ("
                        << F.getNumUses() << " use(s)) ---\n";
      });

      // Iterate over all users of the intrinsic
      // Early increment the loop range since we will replace and delete the
      // user in the process
      for (auto *User : llvm::make_early_inc_range(F.users())) {
        // Ensure the user is a Call instruction; Anything other usage is
        // illegal
        auto *CallInst = llvm::dyn_cast<llvm::CallInst>(User);
        if (!CallInst) {
          IModule.getContext().emitError(
              llvm::formatv("Found a user of intrinsic {0} which is not a "
                            "call instruction: {1}.",
                            IntrinsicName, *User));
          return llvm::PreservedAnalyses::all();
        }

        LLVM_DEBUG({
          luthier::dbgs() << "  Call site in '"
                          << CallInst->getFunction()->getName() << "': ";
          CallInst->print(luthier::dbgs());
          luthier::dbgs() << "\n";
        });

        // Call the IR processor of the intrinsic on the user
        llvm::Expected<IntrinsicIRLoweringInfo> IRLoweringInfoOrErr =
            IRProcessor(F, *CallInst, TM);
        if (auto Err = IRLoweringInfoOrErr.takeError()) {
          IModule.getContext().emitError(CallInst,
                                         llvm::toString(std::move(Err)));
          return llvm::PreservedAnalyses::all();
        }

        // Build the inline-asm constraint string and operand type/value
        // vectors from the IR processor's lowering info.
        const auto &ReturnValInfo = IRLoweringInfoOrErr->getReturnValueInfo();
        std::stringstream ConstraintSS;

        if (!ReturnValInfo.Val->getType()->isVoidTy())
          ConstraintSS << "=" << ReturnValInfo.Constraint;
        // Construct argument type vector
        llvm::SmallVector<llvm::Type *, 4> ArgTypes;
        llvm::SmallVector<llvm::Value *, 4> ArgValues;
        ArgTypes.reserve(IRLoweringInfoOrErr->getArgsInfo().size());
        ArgValues.reserve(IRLoweringInfoOrErr->getArgsInfo().size());
        for (const auto &[I, ArgInfo] :
             llvm::enumerate(IRLoweringInfoOrErr->getArgsInfo())) {
          if (I != 0 || (I == 0 && !ReturnValInfo.Val->getType()->isVoidTy()))
            ConstraintSS << ",";
          ArgTypes.push_back(ArgInfo.Val->getType());
          ArgValues.push_back(const_cast<llvm::Value *>(ArgInfo.Val));
          ConstraintSS << ArgInfo.Constraint;
        }

        // Create the inline-asm placeholder. The opaque key lives in the
        // template-string position (operand 0 of the eventual INLINEASM
        // MachineInstr after ISel), giving the MIR lowering pass a stable
        // handle that survives SelectionDAG
        auto *PlaceHolderInlineAsm = llvm::InlineAsm::get(
            llvm::FunctionType::get(ReturnValInfo.Val->getType(), ArgTypes,
                                    /*isVarArg=*/false),
            IntrinsicName, ConstraintSS.str(),
            /*hasSideEffects=*/true);
        auto *InlineAsmPlaceholderCall =
            llvm::CallInst::Create(PlaceHolderInlineAsm, ArgValues);
        InlineAsmPlaceholderCall->insertBefore(*CallInst->getParent(),
                                               CallInst->getIterator());
        // Replace all occurrences of the user with the inline assembly
        // placeholder
        CallInst->replaceAllUsesWith(InlineAsmPlaceholderCall);

        // Transfer debug info of the original use to the inline assembly
        // placeholder
        InlineAsmPlaceholderCall->copyMetadata(*CallInst);
        InlineAsmPlaceholderCall->setDebugLoc(CallInst->getDebugLoc());

        LLVM_DEBUG({
          luthier::dbgs() << "\n  Placeholder: ";
          InlineAsmPlaceholderCall->print(luthier::dbgs());
          luthier::dbgs() << "\n";
        });

        CallInst->eraseFromParent();
      }
      F.dropAllReferences();
      F.eraseFromParent();
    }
  }

  /// The SVA and workitem-ID `amdgpu-no-*` attributes related to prototype
  /// calling convention implicit arguments
  static constexpr const char *NoAttrNames[] = {
      ScalarValueArgumentInfo<DISPATCH_ID>::NoAttrName,
      ScalarValueArgumentInfo<DISPATCH_PTR>::NoAttrName,
      ScalarValueArgumentInfo<QUEUE_PTR>::NoAttrName,
      ScalarValueArgumentInfo<IMPLICIT_ARG_BUFFER>::NoAttrName,
      ScalarValueArgumentInfo<WORKGROUP_ID_X>::NoAttrName,
      ScalarValueArgumentInfo<WORKGROUP_ID_Y>::NoAttrName,
      ScalarValueArgumentInfo<WORKGROUP_ID_Z>::NoAttrName,
      "amdgpu-no-workitem-id-x",
      "amdgpu-no-workitem-id-y",
      "amdgpu-no-workitem-id-z"};

  const auto &CG = PAM.getResult<PrototypeCallGraphAnalysis>(Prototype);
  llvm::SmallVector<llvm::StringRef, 10> AttrsToDrop;
  if (!CG.isFullyRecovered()) {
    /// Conservatively drop all attributes if the callgraph is not recovered
    /// to force placement of all ABI args
    AttrsToDrop.append(std::begin(NoAttrNames), std::end(NoAttrNames));
  } else {
    /// Otherwise only drop an attribute from all payloads if any payload
    /// requests the ABI arg
    for (const char *AttrName : NoAttrNames) {
      if (llvm::any_of(InjectedPayloads, [&](llvm::Function *F) {
            return !F->hasFnAttribute(AttrName);
          }))
        AttrsToDrop.push_back(AttrName);
    }
  }
  for (llvm::Function *F : InjectedPayloads) {
    for (llvm::StringRef AttrName : AttrsToDrop)
      F->removeFnAttr(AttrName);
  }

  return llvm::PreservedAnalyses::all();
}
} // namespace luthier
