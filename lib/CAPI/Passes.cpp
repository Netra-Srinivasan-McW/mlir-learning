#include "MyDialect/Passes.h"
#include "MyDialect-c/Passes.h"
#include "mlir-c/Conversion.h"

void mydialectRegisterAllPasses(void) {
    mlir::mydialect::registerlowerMyDialectToTosaPass();
    mlir::mydialect::registerFuseAddMulPass();
    mlir::mydialect::registerLowerStablehloToMyDialectPass();
    mlir::mydialect::registerCanonAddMulPass();
    mlir::mydialect::registerLowerMyDialectToArithPass();

    // Registers convert-func-to-llvm, convert-arith-to-llvm,
    // reconcile-unrealized-casts, finalize-memref-to-llvm, etc.
    mlirRegisterConversionPasses();
}