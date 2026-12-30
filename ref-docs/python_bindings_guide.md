# Step-by-Step Guide: Enabling `nanobind` Python Bindings & Tests for a Custom MLIR Dialect (`mydialect`)

This guide walks through every file you need to create or update to expose an out-of-tree MLIR dialect (`mydialect`), its operations, and its compiler passes to Python using **nanobind**, and how to test them end-to-end with LLVM's `lit` and `FileCheck`.

---

## Architecture Overview: How the Layers Connect

Before editing files, it helps to see why MLIR Python bindings have a **C-API layer** in the middle rather than binding C++ classes directly:

```mermaid
flowchart LR
    A["C++ Dialect & Passes<br/>(lib/mydialect/, -fno-rtti)"] --> B["Public C-API<br/>(lib/CAPI/ + include/MyDialect-c/)"]
    B --> C["Aggregate Shared Library<br/>(libMyDialectPythonCAPI.so)"]
    C --> D["Nanobind C++ Extension<br/>(_mydialectNanobind.so, -frtti)"]
    D --> E["Python Package<br/>(mlir_mydialect/ + _mydialect_ops_gen.py)"]
```

### Key Concept: RTTI, `-frtti`, and `-fno-rtti`
- **RTTI (Run-Time Type Information)** embeds extra metadata (`typeinfo`) in compiled binaries so C++ programs can inspect object types at runtime via `dynamic_cast` and `typeid`.
- **`-fno-rtti` (RTTI off):** LLVM and MLIR compile with `-fno-rtti` (`LLVM_ENABLE_RTTI=OFF`) to avoid binary bloat across thousands of IR classes, using `llvm::isa<>`, `llvm::cast<>`, and `TypeID` instead. No C++ `typeinfo` symbols are emitted.
- **`-frtti` (RTTI on):** Python binding libraries like **nanobind** require `-frtti` (and `-fexceptions`) to manage C++ ↔ Python object lifetimes and type checks.
- **Why the C-API boundary is mandatory:** If `-frtti` code (`MyDialectExtensionNanobind.cpp`) directly includes C++ headers from a `-fno-rtti` library (`MyDialect/MyDialect.h`), the linker often fails with `undefined reference to 'typeinfo for ...'`. Keeping the boundary strictly **plain C** (`extern "C"` functions and opaque handles like `MlirContext`, `MlirDialectRegistry`, and `MlirDialectHandle`) isolates the two worlds cleanly.

---

## Step 1: Root Build Configuration

### 1.1 [CMakeLists.txt](file:///home/mcw/Netra/mlir_learning/my-dialect/CMakeLists.txt)

Add `C` to `project(...)`, include `LLVM_CMAKE_DIR` and `HandleLLVMOptions`, and add the `if(MLIR_ENABLE_BINDINGS_PYTHON)` block:

```cmake
cmake_minimum_required(VERSION 3.20)

project(MyMLIRProject LANGUAGES CXX C)

set(STABLEHLO_DIR "/home/mcw/Netra/mlir_learning/stablehlo")
set(STABLEHLO_BUILD_DIR "${STABLEHLO_DIR}/build")
set(STABLEHLO_LLVM_BUILD_DIR "${STABLEHLO_DIR}/llvm-build")

set(LLVM_DIR "${STABLEHLO_LLVM_BUILD_DIR}/lib/cmake/llvm" CACHE PATH "LLVM CMake dir")
set(MLIR_DIR "${STABLEHLO_LLVM_BUILD_DIR}/lib/cmake/mlir" CACHE PATH "MLIR CMake dir")

find_package(MLIR REQUIRED CONFIG)

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")

set(MY_DIALECT_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set(MY_DIALECT_BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR})
set(MLIR_BINARY_DIR ${CMAKE_BINARY_DIR})

if(NOT DEFINED LLVM_TOOLS_DIR)
  set(LLVM_TOOLS_DIR ${LLVM_TOOLS_BINARY_DIR})
endif()

include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED YES)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

include_directories(
  ${LLVM_INCLUDE_DIRS}
  ${MLIR_INCLUDE_DIRS}
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_BINARY_DIR}/include
  ${PROJECT_BINARY_DIR}/include/MyDialect
  ${STABLEHLO_DIR}
  ${STABLEHLO_BUILD_DIR}
)

link_directories(${STABLEHLO_BUILD_DIR}/lib)

add_subdirectory(include)
add_subdirectory(lib)

if(MLIR_ENABLE_BINDINGS_PYTHON)
  message(STATUS "Enabling Python API")
  include(MLIRDetectPythonEnv)
  mlir_configure_python_dev_packages()
  if(NOT MLIR_PYTHON_PACKAGE_PREFIX)
    set(MLIR_PYTHON_PACKAGE_PREFIX "mlir_mydialect" CACHE STRING "" FORCE)
  endif()
  if(NOT MLIR_BINDINGS_PYTHON_NB_DOMAIN)
    set(MLIR_BINDINGS_PYTHON_NB_DOMAIN "mlir_mydialect" CACHE STRING "" FORCE)
  endif()
  if(NOT MLIR_BINDINGS_PYTHON_INSTALL_PREFIX)
    set(MLIR_BINDINGS_PYTHON_INSTALL_PREFIX "python_packages/mydialect/${MLIR_PYTHON_PACKAGE_PREFIX}" CACHE STRING "" FORCE)
  endif()
  add_subdirectory(python)
endif()

add_subdirectory(tools)
if(MLIR_INCLUDE_TESTS)
  add_subdirectory(test)
endif()
```

#### Points to Note
- **Why `include(HandleLLVMOptions)` is needed here (even though C++-only builds worked without it):** Before Python bindings, you only built static libraries and an executable (`my-opt`), neither of which requires `-fPIC`. Once Python bindings are enabled, `MyDialectPythonCAPI` is a **shared library (`.so`)** that links your static `MyDialect` library—so `MyDialect` must compile with `-fPIC`, which `HandleLLVMOptions` turns on automatically (alongside LLVM-compatible compiler/linker flags).
- **Why `include(TableGen)` is optional:** Line 1 of `AddMLIR.cmake` already runs `include(TableGen)`, which is why `mlir_tablegen(...)` works without listing it explicitly.
- **Why `LANGUAGES CXX C`:** LLVM/MLIR/nanobind probe macros may inspect C compiler capabilities in addition to C++.
- **`MLIR_ENABLE_BINDINGS_PYTHON`:** Automatically populated by `find_package(MLIR REQUIRED CONFIG)` when your MLIR build has Python bindings enabled (`ON` in your `llvm-build/lib/cmake/mlir/MLIRConfig.cmake`).
- **`MLIR_BINDINGS_PYTHON_NB_DOMAIN`:** Isolates your nanobind C++ type registry from upstream `mlir` (or other out-of-tree projects). Setting a unique domain (`"mlir_mydialect"`) prevents `RuntimeWarning: nanobind: type '...' was already registered!` if both `mlir` and `mlir_mydialect` are imported in the same Python process.
- **`MLIR_PYTHON_PACKAGE_PREFIX` & `MLIR_BINDINGS_PYTHON_INSTALL_PREFIX`:** Put the built Python package under `build/python_packages/mydialect/mlir_mydialect` so importing `mlir_mydialect` never collides with an installed `mlir` package.

---

### 1.2 [lib/mydialect/CMakeLists.txt](file:///home/mcw/Netra/mlir_learning/my-dialect/lib/mydialect/CMakeLists.txt)

Ensure all transitive MLIR dialect dependencies of StableHLO (`MLIRQuantDialect`, `MLIRShapeDialect`, `MLIRSparseTensorDialect`) are listed in `target_link_libraries(MyDialect PUBLIC ...)`:

```cmake
target_link_libraries(MyDialect PUBLIC
    MLIRIR
    MLIRPass
    MLIRTransforms
    MLIRBufferizationTransforms
    MLIRTosaDialect
    StablehloOps
    StablehloAssemblyFormat
    StablehloBase
    StablehloTypeInference
    Version
    MLIRArithDialect
    MLIRDataLayoutInterfaces
    MLIRInferTypeOpInterface
    MLIRQuantDialect
    MLIRShapeDialect
    MLIRSparseTensorDialect
    MLIRIR
    MLIRSupport
    MLIRTensorDialect
)

target_compile_options(MyDialect PRIVATE -fno-rtti)
```

> [!NOTE]
> When linking `MyDialect` into the shared `libMyDialectPythonCAPI.so` (which links with `-z,defs`), every symbol referenced by `StablehloOps` must resolve—that is why `MLIRQuantDialect`, `MLIRShapeDialect`, and `MLIRSparseTensorDialect` are required here even if `my-opt` already linked cleanly without them or pulled them indirectly.

---

## Step 2: Public C-API Layer (`include/MyDialect-c/` and `lib/CAPI/`)

### 2.1 [include/MyDialect-c/Dialects.h](file:///home/mcw/Netra/mlir_learning/my-dialect/include/MyDialect-c/Dialects.h)

Declares the C dialect handles and extension-registration entry point:

```c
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
```

### 2.2 [include/MyDialect-c/Passes.h](file:///home/mcw/Netra/mlir_learning/my-dialect/include/MyDialect-c/Passes.h)

Declares pass registration for Python `PassManager`:

```c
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
```

### 2.3 [lib/CAPI/Dialects.cpp](file:///home/mcw/Netra/mlir_learning/my-dialect/lib/CAPI/Dialects.cpp)

```cpp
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
```

#### Points to Note
- **Full C++ namespace required:** In [MyDialect.td](file:///home/mcw/Netra/mlir_learning/my-dialect/include/MyDialect/MyDialect.td#L8), `cppNamespace` is `"::mlir::mydialect"`. Because `Dialects.cpp` has no `using namespace mlir;`, `MLIR_DEFINE_CAPI_DIALECT_REGISTRATION` must use `mlir::mydialect::MyDialect` (not `mydialect::MyDialect`).
- **`MLIR_DEFINE_CAPI_DIALECT_REGISTRATION` vs `reg->insert<...>()`:**
  - `MLIR_DEFINE_CAPI_DIALECT_REGISTRATION` generates `mlirGetDialectHandle__<name>__()`, which returns an `MlirDialectHandle` supporting both **lazy registration** (`mlirDialectHandleInsertDialect`) and **eager loading** (`mlirDialectHandleLoadDialect`).
  - Calling `reg->insert<...>()` inside `mydialectRegisterAllExtensions` only registers a dialect into the registry without giving you a handle for `if (load)`. Once `MLIR_DEFINE_CAPI_DIALECT_REGISTRATION` (or upstream `mlir-c/Dialect/Tosa.h`) provides a handle, `reg->insert<...>()` is redundant.
- **Why some dialects don't need upfront registration while others do (input vs output dialects):**
  - **Output dialect (created *by* a pass):** In `LowerToTosa.cpp`, `getDependentDialects` calls `registry.insert<tosa::TosaDialect>()`, so MLIR loads `tosa` automatically when `--lower-mydialect-to-tosa` runs. Similarly, `LowerStablehloToMyDialect.cpp` inserts `mydialect::MyDialect` in `getDependentDialects`.
  - **Input dialect (already *present* in input text):** `ir.Module.parse(...)` runs *before* any pass. If input IR contains `stablehlo.constant` or `!tosa.shape<3>`, the `Context` must already have `stablehlo` and `tosa` registered upfront, or `Module.parse` will fail immediately. *(In `my-opt`, `tools/my-opt.cpp` registers them in C++ before parsing; in Python, `register_dialects` plays that role.)*

### 2.4 [lib/CAPI/Passes.cpp](file:///home/mcw/Netra/mlir_learning/my-dialect/lib/CAPI/Passes.cpp)

```cpp
#include "MyDialect/Passes.h"
#include "MyDialect-c/Passes.h"

void mydialectRegisterAllPasses(void) {
    mlir::mydialect::registerlowerMyDialectToTosaPass();
    mlir::mydialect::registerFuseAddMulPass();
    mlir::mydialect::registerLowerStablehloToMyDialectPass();
    mlir::mydialect::registerCanonAddMulPass();
}
```

#### Points to Note
- **Include paths:** Root `CMakeLists.txt` adds `${PROJECT_SOURCE_DIR}/include` (not `${PROJECT_SOURCE_DIR}`) to `include_directories`, so headers must be included as `"MyDialect/Passes.h"` and `"MyDialect-c/Passes.h"`, never `"include/MyDialect/Passes.h"`.
- **`registerCanonAddMulPass()`:** Automatically generated in `CanonAddMul.h.inc` via `#define GEN_PASS_REGISTRATION` inside [Passes.h](file:///home/mcw/Netra/mlir_learning/my-dialect/include/MyDialect/Passes.h#L32-L33).

### 2.5 [lib/CAPI/CMakeLists.txt](file:///home/mcw/Netra/mlir_learning/my-dialect/lib/CAPI/CMakeLists.txt) and [lib/CMakeLists.txt](file:///home/mcw/Netra/mlir_learning/my-dialect/lib/CMakeLists.txt)

Ensure [lib/CMakeLists.txt](file:///home/mcw/Netra/mlir_learning/my-dialect/lib/CMakeLists.txt) calls `add_subdirectory(CAPI)`. In `lib/CAPI/CMakeLists.txt`:

```cmake
add_mlir_public_c_api_library(MyDialectCAPI
    Dialects.cpp
    Passes.cpp
    LINK_LIBS PUBLIC
    MyDialect
    MLIRIR
    MLIRPass
    MLIRTransforms
    MLIRBufferizationBufferizableOpInterfaceImpl
    MLIRArithBufferizableOpInterfaceImpl
    MLIRTosaDialect
    MLIRArithDialect
    MLIRFuncDialect
    MLIRDataLayoutInterfaces
    MLIRInferTypeOpInterface
    MLIRSupport
)
```

#### Points to Note
- **Every item in `LINK_LIBS PUBLIC` must be a real CMake target:** `add_mlir_public_c_api_library` calls `llvm_add_library`, which loops over `LINK_LIBS PUBLIC` and runs `add_dependencies(obj.MyDialectCAPI <item>)`.
  - Use `MLIRFuncDialect` (the real MLIR target), **not** `MLIRFunc`.
  - Do **not** put raw library names found only via `link_directories` (like `StablehloOps` or `Version`) here—they are not CMake targets and will fail CMake generation. `MyDialectCAPI` inherits them automatically because `MyDialect` links them as `PUBLIC`.
- **Why explicit `DEPENDS MyDialectDialectIncGen CanonAddMulIncGen` is not needed here:** That same loop in `AddLLVM.cmake` runs `add_dependencies(obj.MyDialectCAPI MyDialect)`, and `MyDialect` already depends on all TableGen `.inc` targets—guaranteeing generated headers exist before `Dialects.cpp` and `Passes.cpp` compile.

---

## Step 3: Python Package, TableGen Wrapper & Nanobind Extension (`python/`)

Directory layout:
```text
python/
├── CMakeLists.txt
├── MyDialectExtensionNanobind.cpp
└── mlir_mydialect/
    └── dialects/
        ├── MyPythonOps.td
        └── mydialect.py
```

### 3.1 [MyPythonOps.td](file:///home/mcw/Netra/mlir_learning/my-dialect/python/mlir_mydialect/dialects/MyPythonOps.td)

```tablegen
#ifndef PYTHON_BINDINGS_MY_OPS
#define PYTHON_BINDINGS_MY_OPS

include "MyDialect/MyOps.td"

#endif
```

- **Why a separate wrapper `.td` is needed:** MLIR's `declare_mlir_dialect_python_bindings` derives the output path of `_mydialect_ops_gen.py` from `TD_FILE`'s directory relative to `ROOT_DIR`. Placing `MyPythonOps.td` inside `mlir_mydialect/dialects/` emits `_mydialect_ops_gen.py` right next to `mydialect.py`.

### 3.2 [mydialect.py](file:///home/mcw/Netra/mlir_learning/my-dialect/python/mlir_mydialect/dialects/mydialect.py)

```python
from ._mydialect_ops_gen import *
from .._mlir_libs._mydialectNanobind.mydialect import *
```

- Line 1 imports all TableGen-generated Python op classes (`ConstantOp`, `AddOp`, `MulOp`, `FuseAddMulOp`), adaptors, and builder helpers (`const`, `sum`, `mul`, `fused_add_mul`).
- Line 2 imports `register_dialects` from the `mydialect` submodule created inside `_mydialectNanobind` (`m.def_submodule("mydialect")`).

### 3.3 [MyDialectExtensionNanobind.cpp](file:///home/mcw/Netra/mlir_learning/my-dialect/python/MyDialectExtensionNanobind.cpp)

```cpp
// Nanobind extensions must include C-API headers only (never C++ dialect headers)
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

        // Register external interface extensions (e.g. BufferizableOpInterface)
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
```

#### Points to Note
- **C headers only:** Never include `"MyDialect/MyDialect.h"` or `"mlir/Dialect/Arith.h"` (doesn't exist; the C header is `"mlir-c/Dialect/Arith.h"`). Keeping strictly to C-API headers preserves the `-frtti` / `-fno-rtti` boundary.
- **Why `extRegistry` (`mydialectRegisterAllExtensions`) is always needed, regardless of order with `if (load)`:**
  - `handles[]` + `if (load)` only registers and loads the **dialects themselves** (their ops and types). It does **not** attach external interface models like `BufferizableOpInterface`.
  - `extRegistry` is what attaches those extra interfaces. Putting `extRegistry` **before** `if (load)` queues the extensions so they apply when `if (load)` loads the dialects. Putting `extRegistry` **after** `if (load)` also works because `mlirContextAppendDialectRegistry` sees already-loaded dialects and immediately attaches the new interfaces onto them—either way, you still need `mydialectRegisterAllExtensions(...)` if you want bufferization interfaces.

### 3.4 [python/CMakeLists.txt](file:///home/mcw/Netra/mlir_learning/my-dialect/python/CMakeLists.txt)

```cmake
include(AddMLIRPython)

add_compile_definitions("MLIR_PYTHON_PACKAGE_PREFIX=${MLIR_PYTHON_PACKAGE_PREFIX}.")

declare_mlir_python_sources(MyDialectPythonSources)

declare_mlir_dialect_python_bindings(
  ADD_TO_PARENT MyDialectPythonSources
  ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/mlir_mydialect"
  TD_FILE dialects/MyPythonOps.td
  DIALECT_NAME mydialect
  SOURCES dialects/mydialect.py)

declare_mlir_python_extension(MyDialectPythonSources.NanobindExtension
  MODULE_NAME _mydialectNanobind
  ADD_TO_PARENT MyDialectPythonSources
  SOURCES
    MyDialectExtensionNanobind.cpp
  EMBED_CAPI_LINK_LIBS
    MLIRCAPIIR
    MLIRCAPIArith
    MLIRCAPIFunc
    MLIRCAPITosa
    MLIRCAPIBufferization
    MLIRCAPITransforms
    MyDialectCAPI
)

add_mlir_python_common_capi_library(MyDialectPythonCAPI
  INSTALL_COMPONENT MyDialectPythonModules
  INSTALL_DESTINATION "${MLIR_BINDINGS_PYTHON_INSTALL_PREFIX}/_mlir_libs"
  OUTPUT_DIRECTORY "${MLIR_BINARY_DIR}/${MLIR_BINDINGS_PYTHON_INSTALL_PREFIX}/_mlir_libs"
  RELATIVE_INSTALL_ROOT "../../../.."
  DECLARED_SOURCES
    MyDialectPythonSources
    MLIRPythonSources.Core
    MLIRPythonSources.Dialects.builtin
    MLIRPythonSources.ExecutionEngine
)

add_mlir_python_modules(MyDialectPythonModules
  ROOT_PREFIX "${MLIR_BINARY_DIR}/${MLIR_BINDINGS_PYTHON_INSTALL_PREFIX}"
  INSTALL_PREFIX "${MLIR_BINDINGS_PYTHON_INSTALL_PREFIX}"
  DECLARED_SOURCES
    MyDialectPythonSources
    MLIRPythonSources.Core
    MLIRPythonSources.Dialects.builtin
    MLIRPythonSources.ExecutionEngine
  COMMON_CAPI_LINK_LIBS
    MyDialectPythonCAPI
)
```

#### Points to Note
- **`TD_FILE` and `SOURCES` are relative to `ROOT_DIR`:** Since `ROOT_DIR` is `.../python/mlir_mydialect`, `TD_FILE` must be `dialects/MyPythonOps.td` and `SOURCES` must be `dialects/mydialect.py` (never prefix them with `python/mlir_mydialect/`).
- **`EMBED_CAPI_LINK_LIBS` must cover every C-API dialect handle used in `MyDialectExtensionNanobind.cpp`:** Missing `MLIRCAPIArith` or `MLIRCAPITosa` will cause undefined symbol errors when loading `_mydialectNanobind`.
- **Target naming (`MyDialectCAPI` vs `MyDialectPythonCAPI`):** Never reuse `MyDialectCAPI` in `add_mlir_python_common_capi_library`. `MyDialectCAPI` (from `lib/CAPI/`) is the dialect's static/object C-API library embedded *inside* the aggregate shared library `MyDialectPythonCAPI` (`libMyDialectPythonCAPI.so`).
- **Optional upstream dialect Python wrappers:** Currently only `MLIRPythonSources.Dialects.builtin` is bundled. If you also want Python builder classes like `func.FuncOp` or `arith.ConstantOp` under `mlir_mydialect.dialects`, add `MLIRPythonSources.Dialects.func`, `.arith`, `.tosa`, etc. to `DECLARED_SOURCES` in both `MyDialectPythonCAPI` and `MyDialectPythonModules`.

---

## Step 4: `lit` Testing Infrastructure (`test/`)

`lit` (**LLVM Integrated Tester**) scans `test/` for test files, substitutes placeholders (`%python`, `%s`, `my-opt`, `FileCheck`), runs each file's `RUN:` line, and reports pass/fail. Keeping `lit` config at `test/` lets `test/lit_tests/` (`.mlir` tests) and `test/python/` (`.py` tests) live side by side as siblings:

```text
test/
├── CMakeLists.txt
├── lit.cfg.py
├── lit.site.cfg.py.in
├── lit_tests/          # .mlir regression tests (my-opt)
└── python/             # .py tests + lit.local.cfg
```

### 4.1 [test/CMakeLists.txt](file:///home/mcw/Netra/mlir_learning/my-dialect/test/CMakeLists.txt)

```cmake
llvm_canonicalize_cmake_booleans(
  MLIR_ENABLE_BINDINGS_PYTHON
)

configure_lit_site_cfg(
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.site.cfg.py.in
  ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py
  MAIN_CONFIG
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.cfg.py
)

set(MYDIALECT_TEST_DEPENDS
  FileCheck count not
  my-opt
)

if(MLIR_ENABLE_BINDINGS_PYTHON)
  list(APPEND MYDIALECT_TEST_DEPENDS MyDialectPythonModules)
endif()

add_lit_testsuite(check-mydialect "Running the mydialect regression tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${MYDIALECT_TEST_DEPENDS}
)

set_target_properties(check-mydialect PROPERTIES FOLDER "Tests")

# Optional: adds per-subdirectory targets `check-mydialect-lit_tests` and `check-mydialect-python`
add_lit_testsuites(MYDIALECT ${CMAKE_CURRENT_SOURCE_DIR}
  BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${MYDIALECT_TEST_DEPENDS}
)
```

#### Points to Note
- **Why `llvm_canonicalize_cmake_booleans(MLIR_ENABLE_BINDINGS_PYTHON)` is required:** CMake booleans like `ON`/`OFF` would fail inside Python (`NameError: name 'ON' is not defined`). Canonicalizing converts them to `1`/`0`, which works in both CMake `if(...)` and generated Python (`lit.site.cfg.py`).
- **`add_lit_testsuite` (singular) vs `add_lit_testsuites` (plural):**
  - `add_lit_testsuite(check-mydialect ...)` creates the **all-in-one** target `check-mydialect` (runs both `lit_tests/` and `python/`).
  - `add_lit_testsuites(MYDIALECT ...)` only generates **per-subfolder** shortcut targets (`check-mydialect-lit_tests`, `check-mydialect-python`); it does **not** create `check-mydialect`, so keep `add_lit_testsuite` too.
  - Passing `BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR}` lets `add_lit_testsuites` invoke `llvm-lit build/test --filter=<subdir>` so `lit.site.cfg.py` is always found cleanly.
- **How to rename `check-mydialect-python`:** `add_lit_testsuites` names targets as `check-<lowercase-first-arg>-<subfolder>`. To customize it:
  1. **Explicit custom name:** Add `add_lit_testsuite(my-custom-name "Running python tests" ${CMAKE_CURRENT_BINARY_DIR} ARGS --filter=python DEPENDS ${MYDIALECT_TEST_DEPENDS})` (and optionally pass `SKIP python` to `add_lit_testsuites`).
  2. **Change prefix:** Change `MYDIALECT` in `add_lit_testsuites(<PREFIX> ...)`.
  3. **Rename folder:** Rename `test/python/` to `test/<new_name>/`.

### 4.2 [test/lit.site.cfg.py.in](file:///home/mcw/Netra/mlir_learning/my-dialect/test/lit.site.cfg.py.in)

Bridge template that CMake fills in during configuration to generate `build/test/lit.site.cfg.py`:

```python
@LIT_SITE_CFG_IN_HEADER@

config.llvm_tools_dir = lit_config.substitute("@LLVM_TOOLS_DIR@")
config.mlir_obj_dir = "@MLIR_BINARY_DIR@"
config.mydialect_obj_root = "@MY_DIALECT_BINARY_DIR@"
config.enable_bindings_python = @MLIR_ENABLE_BINDINGS_PYTHON@
config.llvm_shlib_ext = "@SHLIBEXT@"

import lit.llvm
lit.llvm.initialize(lit_config, config)
lit_config.load_config(config, "@CMAKE_CURRENT_SOURCE_DIR@/lit.cfg.py")
```

> [!IMPORTANT]
> Make sure the placeholder matches the exact variable name defined in root `CMakeLists.txt` (`@MY_DIALECT_BINARY_DIR@` with the underscore, or `@CMAKE_BINARY_DIR@`). An undefined `@MYDIALECT_BINARY_DIR@` expands to `""` and breaks tool/test paths.

### 4.3 [test/lit.cfg.py](file:///home/mcw/Netra/mlir_learning/my-dialect/test/lit.cfg.py)

Main `lit` runner config:
- Sets `config.test_source_root = os.path.dirname(__file__)` (`test/`).
- Sets `config.suffixes = [".mlir"]` (global default for `.mlir` tests).
- Adds `build/bin` (`my-opt`) and `llvm_tools_dir` (`FileCheck`, `count`, `not`) to `PATH` and tool substitutions.
- Prepends `build/python_packages/mydialect` to `PYTHONPATH`:
  ```python
  python_path = [os.path.join(config.mlir_obj_dir, "python_packages", "mydialect")]
  if "PYTHONPATH" in os.environ:
      python_path += [os.environ["PYTHONPATH"]]

  llvm_config.with_environment("PYTHONPATH", python_path, append_path=True)
  ```

#### Points to Note
- **Why `mlir-opt` is not listed in `tools` here (unlike `standalone/test/lit.cfg.py`):** An MLIR **plugin** is a shared library (`.so`) dynamically injected into upstream `mlir-opt` via `--load-dialect-plugin` / `--load-pass-plugin`. `standalone` builds a `StandalonePlugin` target and tests it with `mlir-opt`. Because your project compiles its own dedicated `my-opt` executable linking `MyDialect` directly, you have no plugin target and only need `my-opt` in `tools`.
- **Where `%python` comes from:** `llvm_config.use_default_substitutions()` automatically defines `%python` as `sys.executable` (your `llvm-lit` interpreter, which points to `mlir-venv`'s Python).

### 4.4 [test/python/lit.local.cfg](file:///home/mcw/Netra/mlir_learning/my-dialect/test/python/lit.local.cfg)

Folder-local config read automatically by `lit` only inside `test/python/`:

```python
config.suffixes.add(".py")

if not config.enable_bindings_python:
    config.unsupported = True
```

- Adding `.py` here instead of globally in `test/lit.cfg.py` matches MLIR's `standalone` example: `.py` files are treated as tests only under `test/python/`, and if Python bindings are disabled (`0`), `lit` cleanly marks them `UNSUPPORTED` rather than failing.

---

## Step 5: Python Tests (`test/python/`)

### Smoke Tests vs Functional Tests
- **Smoke test (`smoketest.py`):** Quick sanity check proving the Python package imports, dialects register/load, basic IR parses, and nanobind types don't collide.
- **Functional tests (`test_ops.py`, `test_passes.py`):** Verify **what the dialect actually does end-to-end** against its specification—constructing ops via Python builders, reading/mutating attributes, running compiler verifiers (accepting valid IR and rejecting invalid IR), running compiler passes via `PassManager`, and matching the resulting IR output against expected `# CHECK:` patterns with `FileCheck`.
- *(Note on upstream MLIR conventions: `standalone` only includes 1 Python file `smoketest.py`; `arith` includes `arith_dialect.py` and `arith_llvm.py` focused on op builders, flags, and value casters; dialects with lowering/transform passes like `sparse_tensor/passes.py`, `async_dialect.py`, and `gpu/dialect.py` also test `PassManager` directly in Python.)*

---

### 5.1 [test/python/smoketest.py](file:///home/mcw/Netra/mlir_learning/my-dialect/test/python/smoketest.py) — *Package, Registration & Domain Isolation*

```python
# RUN: %python %s 2>&1 | FileCheck %s
import sys

# CHECK: === Testing mlir_mydialect ===
print("=== Testing mlir_mydialect ===", file=sys.stderr)

import mlir_mydialect.ir as ir
from mlir_mydialect.dialects import mydialect

# Lazy registration (load=False): dialects are registered, loaded on demand by parse()
with ir.Context() as ctx:
    mydialect.register_dialects(ctx, load=False)
    module_lazy = ir.Module.parse(
        """
        func.func @lazy_test(%a: i32, %b: i32) -> i32 {
          %c = arith.constant 2 : i32
          %k = mydialect.const 3 : i32 -> i32
          %s = mydialect.sum input1 = %a : i32, input2 = %c : i32 -> i32
          %p = mydialect.mul %s : i32, %k : i32 -> i32
          %f = mydialect.fused_add_mul %a : i32, %b : i32, %c : i32 -> i32
          return %f : i32
        }
        """
    )
    assert module_lazy.operation.verify()
    # CHECK-LABEL: func.func @lazy_test
    # CHECK: arith.constant 2 : i32
    # CHECK: mydialect.const 3 : i32 -> i32
    # CHECK: mydialect.sum input1 = %arg0 : i32, input2 = %c2_i32 : i32 -> i32
    # CHECK: mydialect.mul %{{.*}} : i32, %{{.*}} : i32 -> i32
    # CHECK: mydialect.fused_add_mul %arg0 : i32, %arg1 : i32, %c2_i32 : i32 -> i32
    print(module_lazy, file=sys.stderr)

# Eager registration (load=True): dialects are loaded into the Context immediately
with ir.Context() as ctx:
    mydialect.register_dialects(ctx, load=True)
    module_eager = ir.Module.parse(
        """
        %0 = mydialect.const 1.5 : f32 -> f32
        %1 = mydialect.sum input1 = %0 : f32, input2 = %0 : f32 {contract} -> f32
        """
    )
    assert module_eager.operation.verify()
    # CHECK: mydialect.const 1.500000e+00 : f32 -> f32
    # CHECK: mydialect.sum input1 = %{{.*}} : f32, input2 = %{{.*}} : f32 {contract} -> f32
    print(module_eager, file=sys.stderr)

# Nanobind domain isolation check (only runs if upstream `mlir` is also on PYTHONPATH)
# CHECK-NOT: RuntimeWarning: nanobind: type '{{.*}}' was already registered!
try:
    import mlir.ir  # noqa: F401
except ModuleNotFoundError:
    pass
```

#### How It Works
- **`# RUN: %python %s 2>&1 | FileCheck %s`:** Tells `lit` to execute the script with Python, merge stderr/stdout (`2>&1`), and match printed lines against `# CHECK:` assertions.
- **`with ir.Context() as ctx:`:** Creates an MLIR context (type/attribute/dialect registry owner) that cleans up on exit.
- **Lazy vs Eager registration:** `load=False` inserts dialect handles without loading them until `Module.parse(...)` uses them; `load=True` loads them immediately.
- **Python as a remote control:** Neither `Module.parse` nor Python builders define new op semantics—they invoke your compiled C++ `MyDialect` parser/builders.
- **Guarded `import mlir.ir`:** Upstream `mlir` is not always in `PYTHONPATH`; wrapping it in `try/except ModuleNotFoundError` avoids false crashes when `mlir` isn't present while still checking `CHECK-NOT: RuntimeWarning` whenever it is.

---

### 5.2 [test/python/test_ops.py](file:///home/mcw/Netra/mlir_learning/my-dialect/test/python/test_ops.py) — *Programmatic Op Construction & Verifier Errors*

```python
# RUN: %python %s 2>&1 | FileCheck %s
import array
import sys

import mlir_mydialect.ir as ir
from mlir_mydialect.dialects import mydialect


def run(f):
    print(f"\nTEST: {f.__name__}", file=sys.stderr)
    f()


# CHECK-LABEL: TEST: testConstantOps
@run
def testConstantOps():
    with ir.Context() as ctx, ir.Location.unknown():
        mydialect.register_dialects(ctx, load=True)
        i32 = ir.IntegerType.get_signless(32)
        f32 = ir.F32Type.get()
        tensor_f32 = ir.RankedTensorType.get([2, 2], f32)

        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            # Build via ConstantOp class (gives an OpView with .input / .res properties)
            c_int = mydialect.ConstantOp(i32, ir.IntegerAttr.get(i32, 10))
            assert c_int.input == ir.IntegerAttr.get(i32, 10)
            c_int.input = ir.IntegerAttr.get(i32, 20)

            try:
                c_int.input = None
                raise AssertionError("Expected ValueError when setting input=None")
            except ValueError:
                pass

            # Build via helper function `mydialect.const(...)` (returns an OpResult directly)
            mydialect.const(f32, ir.FloatAttr.get(f32, 2.5))

            buf = array.array("f", [1.0, 2.0, 3.0, 4.0])
            mydialect.const(tensor_f32, ir.DenseElementsAttr.get(buf, type=tensor_f32))

        assert module.operation.verify()
        # CHECK: mydialect.const 20 : i32 -> i32
        # CHECK: mydialect.const 2.500000e+00 : f32 -> f32
        # CHECK: mydialect.const dense<{{\[\[}}1.000000e+00, 2.000000e+00{{\]}}, {{\[}}3.000000e+00, 4.000000e+00{{\]\]}}> : tensor<2x2xf32> -> tensor<2x2xf32>
        print(module, file=sys.stderr)


# CHECK-LABEL: TEST: testArithmeticAndFusionOps
@run
def testArithmeticAndFusionOps():
    with ir.Context() as ctx, ir.Location.unknown():
        mydialect.register_dialects(ctx, load=True)
        f32 = ir.F32Type.get()
        tensor_f32 = ir.RankedTensorType.get([2], f32)

        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            a = mydialect.const(f32, ir.FloatAttr.get(f32, 1.5))
            b = mydialect.const(f32, ir.FloatAttr.get(f32, 2.0))

            # Class style: AddOp (has .input1, .input2, .res)
            sum_op = mydialect.AddOp(f32, a, b)
            sum_op.operation.attributes["contract"] = ir.UnitAttr.get()
            assert sum_op.input1 == a and sum_op.input2 == b

            # Helper style: mul(...) returns Value directly
            prod = mydialect.mul(f32, sum_op.res, b)

            # Class style: FuseAddMulOp
            fused = mydialect.FuseAddMulOp(f32, a, sum_op.res, prod)
            assert fused.input1 == a and fused.input2 == sum_op.res and fused.input3 == prod

            # Tensor variant via helper functions
            t_buf = array.array("f", [1.0, 2.0])
            t = mydialect.const(tensor_f32, ir.DenseElementsAttr.get(t_buf, type=tensor_f32))
            mydialect.fused_add_mul(tensor_f32, t, t, t)

        assert module.operation.verify()
        # CHECK: mydialect.sum input1 = %{{.*}} : f32, input2 = %{{.*}} : f32 {contract} -> f32
        # CHECK: mydialect.mul %{{.*}} : f32, %{{.*}} : f32 -> f32
        # CHECK: mydialect.fused_add_mul %{{.*}} : f32, %{{.*}} : f32, %{{.*}} : f32 -> f32
        # CHECK: mydialect.fused_add_mul %{{.*}} : tensor<2xf32>, %{{.*}} : tensor<2xf32>, %{{.*}} : tensor<2xf32> -> tensor<2xf32>
        print(module, file=sys.stderr)


# CHECK-LABEL: TEST: testVerifierErrors
@run
def testVerifierErrors():
    # 1. SameOperandsAndResultElementType violation (i32 inputs -> f32 result)
    with ir.Context() as ctx, ir.Location.unknown():
        mydialect.register_dialects(ctx, load=True)
        i32 = ir.IntegerType.get_signless(32)
        f32 = ir.F32Type.get()

        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            c = mydialect.const(i32, ir.IntegerAttr.get(i32, 1))
            mydialect.sum(f32, c, c)

        try:
            module.operation.verify()
            raise AssertionError("Expected MLIRError for mismatched element types")
        except ir.MLIRError as err:
            # CHECK: MISMATCH_OK:
            # CHECK: {{.*}}'mydialect.sum' op requires the same element type
            print("MISMATCH_OK:", err, file=sys.stderr)

    # 2. Invalid attribute for mydialect.const (ArrayAttr is not TypedAttrInterface)
    with ir.Context() as ctx, ir.Location.unknown():
        mydialect.register_dialects(ctx, load=True)
        try:
            ir.Module.parse("%0 = mydialect.const [1, 2] -> i32")
            raise AssertionError("Expected MLIRError for non-TypedAttrInterface input")
        except ir.MLIRError as err:
            # CHECK: CONST_ATTR_OK:
            # CHECK: {{.*}}invalid kind of attribute specified
            print("CONST_ATTR_OK:", err, file=sys.stderr)
```

#### How It Works
- **`@run` decorator:** Prints `TEST: <name>` and executes each test function in isolation (mirroring upstream `arith_dialect.py`).
- **`ir.Location.unknown()` & `ir.InsertionPoint(module.body)`:** Every op needs a source location and insertion cursor; `InsertionPoint(module.body)` appends newly constructed ops directly inside `module { ... }`.
- **Class (`AddOp`) vs Helper (`mydialect.sum`):** `_mydialect_ops_gen.py` generates both an `OpView` class (exposing `.input1`, `.res`, `.operation.attributes`) and a convenience function returning the `OpResult` `Value` directly for chaining.
- **`array.array("f", ...)`:** `DenseElementsAttr.get` uses Python's buffer protocol (`array.array` or NumPy arrays) to copy dense tensor data straight into C++.
- **Multi-line `FileCheck` for `ir.MLIRError`:** `MLIRError` formats as `Verification failed:\nerror: ...` across multiple lines, and `FileCheck`'s `{{.*}}` only matches within a single line—so split label and diagnostic text across two `# CHECK:` lines.

---

### 5.3 [test/python/test_passes.py](file:///home/mcw/Netra/mlir_learning/my-dialect/test/python/test_passes.py) — *Pass Execution & Lowering Pipelines*

```python
# RUN: %python %s 2>&1 | FileCheck %s
import sys

import mlir_mydialect.ir as ir
from mlir_mydialect.dialects import mydialect
from mlir_mydialect.passmanager import PassManager


def run(f):
    print(f"\nTEST: {f.__name__}", file=sys.stderr)
    f()


# CHECK-LABEL: TEST: testCanonAddMulPass
@run
def testCanonAddMulPass():
    with ir.Context() as ctx:
        mydialect.register_dialects(ctx, load=True)
        module = ir.Module.parse(
            """
            func.func @int_ax_ay(%a: i32, %x: i32, %y: i32) -> i32 {
              %lhs = mydialect.mul %a : i32, %x : i32 -> i32
              %rhs = mydialect.mul %a : i32, %y : i32 -> i32
              %res = mydialect.sum input1 = %lhs : i32, input2 = %rhs : i32 -> i32
              return %res : i32
            }
            func.func @float_no_contract(%a: f16, %x: f16, %y: f16) -> f16 {
              %lhs = mydialect.mul %a : f16, %x : f16 {contract} -> f16
              %rhs = mydialect.mul %a : f16, %y : f16 {contract} -> f16
              %res = mydialect.sum input1 = %lhs : f16, input2 = %rhs : f16 -> f16
              return %res : f16
            }
            """
        )
        PassManager.parse("builtin.module(canon-add-mul)").run(module.operation)
        assert module.operation.verify()
        # CHECK-LABEL: func.func @int_ax_ay
        # CHECK: mydialect.sum
        # CHECK-NEXT: mydialect.mul
        # CHECK-LABEL: func.func @float_no_contract
        # CHECK: mydialect.mul
        # CHECK-NEXT: mydialect.mul
        # CHECK-NEXT: mydialect.sum
        print(module, file=sys.stderr)


# CHECK-LABEL: TEST: testFuseAddMulAndCanonicalize
@run
def testFuseAddMulAndCanonicalize():
    with ir.Context() as ctx:
        mydialect.register_dialects(ctx, load=True)
        module = ir.Module.parse(
            """
            func.func @fuse_int(%a: i32, %b: i32, %c: i32) -> i32 {
              %sum = mydialect.sum input1 = %a : i32, input2 = %b : i32 -> i32
              %res = mydialect.mul %sum : i32, %c : i32 -> i32
              return %res : i32
            }
            """
        )
        PassManager.parse("builtin.module(fuse-add-mul)").run(module.operation)
        assert module.operation.verify()
        # CHECK-LABEL: func.func @fuse_int
        # CHECK-NOT: mydialect.sum
        # CHECK: mydialect.fused_add_mul
        print(module, file=sys.stderr)


# CHECK-LABEL: TEST: testLowerMyDialectToTosa
@run
def testLowerMyDialectToTosa():
    with ir.Context() as ctx:
        mydialect.register_dialects(ctx, load=True)
        module = ir.Module.parse(
            """
            func.func @tensor_const_and_sum(%arg0: tensor<4xi32>) -> tensor<4xi32> {
              %c = mydialect.const dense<[1, 2, 3, 4]> : tensor<4xi32> -> tensor<4xi32>
              %0 = mydialect.sum input1 = %arg0 : tensor<4xi32>, input2 = %c : tensor<4xi32> -> tensor<4xi32>
              return %0 : tensor<4xi32>
            }
            func.func @shape_add() -> !tosa.shape<3> {
              %s1 = tosa.const_shape values(dense<[1, 2, 3]> : tensor<3xindex>) : () -> !tosa.shape<3>
              %s2 = tosa.const_shape values(dense<[4, 5, 6]> : tensor<3xindex>) : () -> !tosa.shape<3>
              %res = mydialect.sum input1 = %s1 : !tosa.shape<3>, input2 = %s2 : !tosa.shape<3> -> !tosa.shape<3>
              return %res : !tosa.shape<3>
            }
            """
        )
        PassManager.parse("builtin.module(lower-mydialect-to-tosa)").run(module.operation)
        assert module.operation.verify()
        # CHECK-LABEL: func.func @tensor_const_and_sum
        # CHECK: tosa.const
        # CHECK: tosa.add
        # CHECK-LABEL: func.func @shape_add
        # CHECK: tosa.add_shape
        print(module, file=sys.stderr)


# CHECK-LABEL: TEST: testLowerStablehloToMyDialect
@run
def testLowerStablehloToMyDialect():
    with ir.Context() as ctx:
        mydialect.register_dialects(ctx, load=True)
        module = ir.Module.parse(
            """
            func.func @shlo_const() -> tensor<2x2xf32> {
              %0 = stablehlo.constant dense<[[0.0, 1.0], [2.0, 3.0]]> : tensor<2x2xf32>
              return %0 : tensor<2x2xf32>
            }
            """
        )
        PassManager.parse("builtin.module(lower-stablehlo-to-mydialect)").run(module.operation)
        assert module.operation.verify()
        # CHECK-LABEL: func.func @shlo_const
        # CHECK-NOT: stablehlo.constant
        # CHECK: mydialect.const dense<{{\[\[}}0.000000e+00, 1.000000e+00{{\]}}, {{\[}}2.000000e+00, 3.000000e+00{{\]\]}}> : tensor<2x2xf32> -> tensor<2x2xf32>
        print(module, file=sys.stderr)
```

#### How It Works
- **`PassManager.parse("builtin.module(<pass-name>)").run(module.operation)`:** Runs any pass registered by `mydialectRegisterAllPasses()` inside [lib/CAPI/Passes.cpp](file:///home/mcw/Netra/mlir_learning/my-dialect/lib/CAPI/Passes.cpp) directly on the in-memory `module.operation`. (`builtin.module(...)` matches the `OperationPass<ModuleOp>` anchor used by your passes.)
- **`stablehlo.*` & `!tosa.shape` parsing:** Works because `tosa` and `stablehlo` handles are registered inside `register_dialects(...)` before `ir.Module.parse(...)` runs.
- **Compiler pass execution vs JIT runtime execution:** Here "execution" validates compiler pass transformations (`canon-add-mul`, `fuse-add-mul`, `lower-mydialect-to-tosa`, `lower-stablehlo-to-mydialect`). Numerical CPU execution via `ExecutionEngine` would additionally require lowering from TOSA all the way to LLVM IR.

---

## Step 6: Configure, Build & Run Commands

Run from `/home/mcw/Netra/mlir_learning/my-dialect`:

```bash
# 1. Configure CMake (pass both Python3_EXECUTABLE and Python_EXECUTABLE because
#    MLIRDetectPythonEnv.cmake searches for both Python3 and Python, and nanobind lives in mlir-venv)
cmake -B build -S . \
  -DPython3_EXECUTABLE=/home/mcw/Netra/miniconda3/envs/mlir-venv/bin/python \
  -DPython_EXECUTABLE=/home/mcw/Netra/miniconda3/envs/mlir-venv/bin/python

# 2. Build everything (C++ library, CAPI, nanobind extension, Python package, my-opt)
cmake --build build --parallel "$(nproc)"

# 3. Run all tests (4 .mlir lit tests + 3 .py tests)
cmake --build build --target check-mydialect

# 4. Run only the Python tests
cmake --build build --target check-mydialect-python

# 5. (Optional) Run an individual Python test directly with verbose lit output
/home/mcw/Netra/mlir_learning/stablehlo/llvm-build/bin/llvm-lit -v build/test --filter=python/test_passes.py
```

### Quick Manual Verification Command

```bash
PYTHONPATH="$(pwd)/build/python_packages/mydialect" \
  /home/mcw/Netra/miniconda3/envs/mlir-venv/bin/python -c '
import mlir_mydialect.ir as ir
from mlir_mydialect.dialects import mydialect
from mlir_mydialect.passmanager import PassManager

with ir.Context() as ctx:
    mydialect.register_dialects(ctx, load=True)
    m = ir.Module.parse("""
      func.func @demo(%a: tensor<4xi32>) -> tensor<4xi32> {
        %c = mydialect.const dense<[1, 2, 3, 4]> : tensor<4xi32> -> tensor<4xi32>
        %s = mydialect.sum input1 = %a : tensor<4xi32>, input2 = %c : tensor<4xi32> -> tensor<4xi32>
        return %s : tensor<4xi32>
      }
    """)
    PassManager.parse("builtin.module(lower-mydialect-to-tosa)").run(m.operation)
    print(m)
'
```
