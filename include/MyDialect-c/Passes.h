#ifndef MYDIALECT_C_PASSES_H
#define MYDIALECT_C_PASSES_H

#include "mlir-c/Support.h"
#ifdef __cplusplus
extern "C" {
#endif

MLIR_CAPI_EXPORTED void mydialectRegisterAllPasses(void);

#ifdef __cplusplus
}
#endif

#endif // MYDIALECT_C_PASSES_H