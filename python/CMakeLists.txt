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
    MLIRCAPIConversion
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
