#include "cpu/include/TritonCPUToLLVM/Passes.h"

#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Vector/Transforms/LoweringPatterns.h"
#include "mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir {
namespace triton {
namespace cpu {

#define GEN_PASS_DEF_CONVERTVECTORTOLLVMCPU
#include "cpu/include/TritonCPUToLLVM/Passes.h.inc"

namespace {

/// The default path of upstream's `convert-vector-to-llvm`, without the
/// optional target-specific dialects (Neon, SVE, X86) that pass links in.
/// libtriton does not carry those dialects, and the SME pipeline does not
/// use them.
struct ConvertVectorToLLVMCPUPass
    : public impl::ConvertVectorToLLVMCPUBase<ConvertVectorToLLVMCPUPass> {
  using ConvertVectorToLLVMCPUBase::ConvertVectorToLLVMCPUBase;

  void runOnOperation() override {
    MLIRContext *ctx = &getContext();

    // Perform progressive lowering of operations on slices and all
    // contraction operations. Also materializes masks, lowers vector.step,
    // rank-reduces FMA, applies folding and DCE.
    {
      RewritePatternSet patterns(ctx);
      vector::populateVectorToVectorCanonicalizationPatterns(patterns);
      vector::populateVectorBitCastLoweringPatterns(patterns);
      vector::populateVectorBroadcastLoweringPatterns(patterns);
      vector::populateVectorContractLoweringPatterns(
          patterns, vector::VectorContractLowering::Dot);
      vector::populateVectorMaskOpLoweringPatterns(patterns);
      vector::populateVectorShapeCastLoweringPatterns(patterns);
      vector::populateVectorInterleaveLoweringPatterns(patterns);
      vector::populateVectorTransposeLoweringPatterns(
          patterns, vector::VectorTransposeLowering::EltWise);
      // Vector transfer ops with rank > 1 should be lowered with VectorToSCF.
      vector::populateVectorTransferLoweringPatterns(patterns,
                                                     /*maxTransferRank=*/1);
      vector::populateVectorMaskMaterializationPatterns(
          patterns, /*force32BitVectorIndices=*/false);
      vector::populateVectorInsertExtractStridedSliceTransforms(patterns);
      vector::populateVectorRankReducingFMAPattern(patterns);
      vector::populateVectorGatherLoweringPatterns(patterns);
      vector::populateVectorFromElementsUnrollPatterns(patterns);
      vector::populateVectorToElementsUnrollPatterns(patterns);
      (void)applyPatternsGreedily(getOperation(), std::move(patterns));
    }

    // Convert to the LLVM IR dialect.
    LowerToLLVMOptions options(ctx);
    LLVMTypeConverter converter(ctx, options);
    RewritePatternSet patterns(ctx);
    vector::populateVectorTransferLoweringPatterns(patterns);
    populateVectorToLLVMConversionPatterns(converter, patterns);

    LLVMConversionTarget target(*ctx);
    target.addLegalDialect<arith::ArithDialect>();
    target.addLegalDialect<memref::MemRefDialect>();
    target.addLegalOp<UnrealizedConversionCastOp>();

    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>> createConvertVectorToLLVMCPUPass() {
  return std::make_unique<ConvertVectorToLLVMCPUPass>();
}

} // namespace cpu
} // namespace triton
} // namespace mlir
