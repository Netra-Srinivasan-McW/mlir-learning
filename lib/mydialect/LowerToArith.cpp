#include "MyDialect/Passes.h"
#include "MyDialect/MyOps.h"
#include "MyDialect/MyDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"

using namespace mlir;

namespace {

// 1. mydialect.const -> arith.constant
struct ConstOpLowering : public OpConversionPattern<mydialect::ConstantOp> {
  using OpConversionPattern<mydialect::ConstantOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(mydialect::ConstantOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Type resultType = op.getType();
    TypedAttr value = op.getInput();
    if (!arith::ConstantOp::isBuildableWith(value, resultType))
      return rewriter.notifyMatchFailure(
          op, "attribute/type is not supported by arith.constant");

    rewriter.replaceOpWithNewOp<arith::ConstantOp>(op, resultType, value);
    return success();
  }
};

// 2. Shared lowering for binary ops:
//    - mydialect.sum -> arith.addi / arith.addf
//    - mydialect.mul -> arith.muli / arith.mulf
template <typename SrcOp, typename IntArithOp, typename FloatArithOp>
struct BinaryOpLowering : public OpConversionPattern<SrcOp> {
  using OpConversionPattern<SrcOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(
      SrcOp op, typename SrcOp::Adaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    Value lhs = adaptor.getInput1();
    Value rhs = adaptor.getInput2();
    Type resultType = op.getType();

    if (lhs.getType() != resultType || rhs.getType() != resultType)
      return rewriter.notifyMatchFailure(
          op, "arith ops require identical operand and result types");

    Type elemType = getElementTypeOrSelf(resultType);
    if (elemType.isSignlessInteger()) {
      rewriter.replaceOpWithNewOp<IntArithOp>(op, resultType, lhs, rhs);
      return success();
    }
    if (isa<FloatType>(elemType)) {
      rewriter.replaceOpWithNewOp<FloatArithOp>(op, resultType, lhs, rhs);
      return success();
    }
    return rewriter.notifyMatchFailure(
        op, "expected signless integer or floating-point element type");
  }
};

// 3. mydialect.fused_add_mul(a, b, c) -> (a + b) * c
struct FuseAddMulOpLowering
    : public OpConversionPattern<mydialect::FuseAddMulOp> {
  using OpConversionPattern<mydialect::FuseAddMulOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(mydialect::FuseAddMulOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Value a = adaptor.getInput1();
    Value b = adaptor.getInput2();
    Value c = adaptor.getInput3();
    Type resultType = op.getType();

    if (a.getType() != resultType || b.getType() != resultType ||
        c.getType() != resultType)
      return rewriter.notifyMatchFailure(
          op, "arith ops require identical operand and result types");

    Location loc = op.getLoc();
    Type elemType = getElementTypeOrSelf(resultType);
    if (elemType.isSignlessInteger()) {
      Value sum = arith::AddIOp::create(rewriter, loc, resultType, a, b);
      rewriter.replaceOpWithNewOp<arith::MulIOp>(op, resultType, sum, c);
      return success();
    }
    if (isa<FloatType>(elemType)) {
      Value sum = arith::AddFOp::create(rewriter, loc, resultType, a, b);
      rewriter.replaceOpWithNewOp<arith::MulFOp>(op, resultType, sum, c);
      return success();
    }
    return rewriter.notifyMatchFailure(
        op, "expected signless integer or floating-point element type");
  }
};

// 4. Pass definition
struct LowerMyDialectToArithPass
    : public PassWrapper<LowerMyDialectToArithPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerMyDialectToArithPass)

  StringRef getArgument() const final { return "lower-mydialect-to-arith"; }
  StringRef getDescription() const final {
    return "Lower mydialect ops to arith";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect>();
  }

  void runOnOperation() override {
    ConversionTarget target(getContext());
    target.addLegalDialect<arith::ArithDialect>();
    target.addLegalDialect<func::FuncDialect>();
    target.addIllegalDialect<mydialect::MyDialect>();

    RewritePatternSet patterns(&getContext());
    patterns.add<
        ConstOpLowering,
        BinaryOpLowering<mydialect::AddOp, arith::AddIOp, arith::AddFOp>,
        BinaryOpLowering<mydialect::MulOp, arith::MulIOp, arith::MulFOp>,
        FuseAddMulOpLowering>(&getContext());

    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

namespace mlir {
namespace mydialect {

std::unique_ptr<Pass> createLowerMyDialectToArithPass() {
  return std::make_unique<LowerMyDialectToArithPass>();
}

void registerLowerMyDialectToArithPass() {
  PassRegistration<LowerMyDialectToArithPass>();
}

} // namespace mydialect
} // namespace mlir
