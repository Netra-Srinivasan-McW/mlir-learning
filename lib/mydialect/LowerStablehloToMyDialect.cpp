#include "MyDialect/Passes.h"
#include "MyDialect/MyOps.h"
#include "MyDialect/MyDialect.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"

#include "mlir/Dialect/Quant/IR/QuantTypes.h" // for quantized check handle

using namespace mlir;

struct StablehloConstantOpLowering : public OpConversionPattern<stablehlo::ConstantOp> {
    using OpConversionPattern<stablehlo::ConstantOp>::OpConversionPattern;

    LogicalResult matchAndRewrite(stablehlo::ConstantOp op, OpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        // Type Conversion: Called if type converter is written
        Type targetType = op.getType();
        if (const TypeConverter *converter = getTypeConverter()) {
            targetType = converter->convertType(targetType);
            if (!targetType)
                return rewriter.notifyMatchFailure(op, "failed to convert constant result type");
        }

        // Validate RankedTensorType + ElementsAttr subtypes
        mlir::RankedTensorType resultType = dyn_cast<RankedTensorType>(targetType);
        if (!resultType)
            return rewriter.notifyMatchFailure(op, "result must be a ranked tensor");

        mlir::TypedAttr typedAttr = dyn_cast<TypedAttr>(op.getValue());
        if (!typedAttr)
            return rewriter.notifyMatchFailure(op, "constant value must implement TypedAttr");

        // For quantized result types, compare against the underlying storage type (e.g. i8)
        Type expectedElemType = resultType.getElementType();
        if (quant::QuantizedType quantType = dyn_cast<quant::QuantizedType>(expectedElemType))
            expectedElemType = quantType.getStorageType();

        if (op.getValue().getElementType() != expectedElemType)
            return rewriter.notifyMatchFailure(
                op, "constant element type must match result element type (or quantized storage type)");

        // Create mydialect.const and forward any discardable attributes
        mydialect::ConstantOp newOp = rewriter.replaceOpWithNewOp<mydialect::ConstantOp>(op, resultType, typedAttr);
        for (NamedAttribute attr : op->getDiscardableAttrs())
            newOp->setAttr(attr.getName(), attr.getValue());

        return success();

    }
};

struct StablehloAddOpLowering : public OpConversionPattern<stablehlo::AddOp> {
    using OpConversionPattern<stablehlo::AddOp>::OpConversionPattern;

    LogicalResult matchAndRewrite(stablehlo::AddOp op, OpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        // Type conversion
        Type targetType = op.getType();
        if (const TypeConverter *converter = getTypeConverter()) {
            targetType = converter->convertType(targetType);
            if (!targetType)
                return rewriter.notifyMatchFailure(op, "failed to convert add result type");
        }

        // Ensure RankedTensorType
        mlir::RankedTensorType resultType = dyn_cast<RankedTensorType>(targetType);
        if (!resultType)
            return rewriter.notifyMatchFailure(op, "result must be a ranked tensor");

        // Enforce mydialect.sum's SameOperandsAndResultElementType
        Type lhsElemTy = getElementTypeOrSelf(adaptor.getLhs().getType());
        Type rhsElemTy = getElementTypeOrSelf(adaptor.getRhs().getType());
        if (lhsElemTy != resultType.getElementType() || rhsElemTy != resultType.getElementType())
            return rewriter.notifyMatchFailure(op, "lhs, rhs, and result must have the same element type");

        // Create mydialect.sum using adaptor operands + forward discardable attrs
        mydialect::AddOp newOp = rewriter.replaceOpWithNewOp<mydialect::AddOp>(
            op, resultType, adaptor.getLhs(), adaptor.getRhs());

        for (NamedAttribute attr : op->getDiscardableAttrs())
            newOp->setAttr(attr.getName(), attr.getValue());

        return success();
    }
};

struct LowerStablehloToMyDialectPass : public PassWrapper<LowerStablehloToMyDialectPass, OperationPass<ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerStablehloToMyDialectPass)

    StringRef getArgument() const final { return "lower-stablehlo-to-mydialect"; }
    StringRef getDescription() const final {
    return "Lower stablehlo ops to mydialect";
    }

    // target should be the dependent dialect
    // since the source dialect will be loaded
    // when input IR is parsed
    void getDependentDialects(DialectRegistry &registry) const override {
        registry.insert<mydialect::MyDialect>();
    }

    void runOnOperation() override {
        ConversionTarget target(getContext());
        target.addLegalDialect<mydialect::MyDialect>();
        target.addLegalDialect<func::FuncDialect>();
        target.addIllegalOp<stablehlo::ConstantOp>();
        // target.addIllegalDialect<stablehlo::StablehloDialect>();

        TypeConverter typeConverter;
        // Default rule: keep types unchanged
        typeConverter.addConversion([](Type type) { return type; });

        RewritePatternSet patterns(&getContext());

        patterns.add<StablehloConstantOpLowering>(typeConverter, &getContext());
        patterns.add<StablehloAddOpLowering>(typeConverter, &getContext());

        if (failed(applyPartialConversion(getOperation(), target, std::move(patterns))))        
            signalPassFailure();
    }
};

namespace mlir {
namespace mydialect {

// defining the ones initialized in Passes.h
std::unique_ptr<Pass> createLowerStablehloToMyDialectPass() {
    return std::make_unique<LowerStablehloToMyDialectPass>();
}

void registerLowerStablehloToMyDialectPass() {
    PassRegistration<LowerStablehloToMyDialectPass>();
}

} // namespace mydialect
} // namespace mlir
