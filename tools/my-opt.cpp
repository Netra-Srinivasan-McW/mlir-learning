#include "MyDialect/MyDialect.h"
#include "MyDialect/Passes.h"

#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tosa/IR/TosaOps.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "mlir/Dialect/Quant/IR/Quant.h" // all dialects used in IRs, patterns and passes to be mentioned here

#include "mlir/Transforms/Passes.h" // for --canonicalize registration
#include "mlir/Conversion/Passes.h" // for CLI testing of llvm lowering

int main(int argc, char **argv) {
    mlir::DialectRegistry registry;

    // Register our custom dialect.
    registry.insert<mlir::mydialect::MyDialect>();
    registry.insert<mlir::func::FuncDialect>();
    registry.insert<mlir::tosa::TosaDialect>();
    registry.insert<mlir::stablehlo::StablehloDialect>();
    registry.insert<mlir::quant::QuantDialect>(); // for quantization dtype handling in const

    // Register pass CLI flag
    mlir::mydialect::registerlowerMyDialectToTosaPass();
    mlir::mydialect::registerFuseAddMulPass();
    mlir::mydialect::registerLowerStablehloToMyDialectPass();
    mlir::mydialect::registerLowerMyDialectToArithPass();

    // Register MLIR's standard transform passes (enables --canonicalize, --cse, etc.)
    mlir::registerCanonicalizerPass();

    // Register pass - canonicalization
    mlir::mydialect::registerCanonAddMul();

    // for CLI testing of llvm lowering
    mlir::registerArithToLLVMConversionPass();
    mlir::registerConvertFuncToLLVMPass();
    mlir::registerReconcileUnrealizedCastsPass();

    return mlir::failed(
        mlir::MlirOptMain(
            argc,
            argv,
            "My Dialect Optimizer\n",
            registry
        )
    );
}