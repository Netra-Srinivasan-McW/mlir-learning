#include "MyDialect-c/Dialects.h"
#include "MyDialect/MyDialect.h"

#include "mlir/CAPI/IR.h"
#include "mlir/CAPI/Registration.h"
#include "mlir/Dialect/Bufferization/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Arith/Transforms/BufferizableOpInterfaceImpl.h"
#include "stablehlo/dialect/StablehloOps.h"

MLIR_DEFINE_CAPI_DIALECT_REGISTRATION(MyDialect, mydialect, mlir::mydialect::MyDialect);
MLIR_DEFINE_CAPI_DIALECT_REGISTRATION(Stablehlo, stablehlo, mlir::stablehlo::StablehloDialect);

void mydialectRegisterAllExtensions(MlirDialectRegistry registry) {
  mlir::DialectRegistry *reg = unwrap(registry);
  mlir::bufferization::registerBufferizableOpInterfaceExternalModels(*reg);
  mlir::arith::registerBufferizableOpInterfaceExternalModels(*reg);
}
