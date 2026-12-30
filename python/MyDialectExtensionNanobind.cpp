// nanobind scripts to contain c scripts, not low level c++ scripts
#include "mlir/Bindings/Python/IRCore.h"
#include "mlir/Bindings/Python/IRTypes.h"
#include "mlir/Bindings/Python/Nanobind.h"
#include "mlir/Bindings/Python/NanobindAdaptors.h"
#include "mlir-c/Dialect/Arith.h"
#include "mlir-c/Dialect/Bufferization.h"
#include "mlir-c/Dialect/Func.h"
#include "mlir-c/Dialect/Tosa.h"
#include "MyDialect-c/Dialects.h"
#include "MyDialect-c/Passes.h"

namespace nb = nanobind;

NB_MODULE(_mydialectNanobind, m) {
  auto mydialectM = m.def_submodule("mydialect");

  mydialectRegisterAllPasses();

  mydialectM.def(
      "register_dialects",
      [](mlir::python::MLIR_BINDINGS_PYTHON_DOMAIN::DefaultingPyMlirContext
             context,
         bool load) {
        MlirContext ctx = context.get()->get();

        MlirDialectRegistry registry = mlirDialectRegistryCreate();
        MlirDialectHandle handles[] = {
            mlirGetDialectHandle__mydialect__(),
            mlirGetDialectHandle__arith__(),
            mlirGetDialectHandle__func__(),
            mlirGetDialectHandle__bufferization__(),
            mlirGetDialectHandle__tosa__(),
            mlirGetDialectHandle__stablehlo__()
        };
        for (MlirDialectHandle h : handles)
          mlirDialectHandleInsertDialect(h, registry);

        mlirContextAppendDialectRegistry(ctx, registry);
        mlirDialectRegistryDestroy(registry);

        // placed before load to ensure registering of registries are done before loading
        // placing after also works
        MlirDialectRegistry extRegistry = mlirDialectRegistryCreate();
        mydialectRegisterAllExtensions(extRegistry);
        mlirContextAppendDialectRegistry(ctx, extRegistry);
        mlirDialectRegistryDestroy(extRegistry);

        if (load)
          for (MlirDialectHandle h : handles)
            mlirDialectHandleLoadDialect(h, ctx);
      },
      nb::arg("context").none() = nb::none(), nb::arg("load") = false);
}
