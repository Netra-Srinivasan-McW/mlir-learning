#include "MyDialect/Passes.h"
#include "MyDialect-c/Passes.h"

void mydialectRegisterAllPasses(void) {
    mlir::mydialect::registerlowerMyDialectToTosaPass();
    mlir::mydialect::registerFuseAddMulPass();
    mlir::mydialect::registerLowerStablehloToMyDialectPass();
    mlir::mydialect::registerCanonAddMulPass();
    mlir::mydialect::registerLowerMyDialectToArithPass();
}