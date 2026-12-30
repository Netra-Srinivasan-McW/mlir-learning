#ifndef MYDIALECT_C_DIALECTS_H
#define MYDIALECT_C_DIALECTS_H

#include "mlir-c/IR.h"
#include "mlir-c/Support.h"
#ifdef __cplusplus
extern "C" {
#endif

MLIR_DECLARE_CAPI_DIALECT_REGISTRATION(MyDialect, mydialect);
MLIR_DECLARE_CAPI_DIALECT_REGISTRATION(Stablehlo, stablehlo);

MLIR_CAPI_EXPORTED void mydialectRegisterAllExtensions(MlirDialectRegistry registry);
#ifdef __cplusplus
}
#endif

#endif // MYDIALECT_C_DIALECTS_H
