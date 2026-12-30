cmake_minimum_required(VERSION 3.20)

project (MyMLIRProject LANGUAGES CXX C)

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

if (NOT DEFINED LLVM_TOOLS_DIR)
  set(LLVM_TOOLS_DIR ${LLVM_TOOLS_BINARY_DIR})
endif()

include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)


set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED YES)

# Adding StableHLO's source and build include include_directories
set(STABLEHLO_DIR "/home/mcw/Netra/mlir_learning/stablehlo")
set(STABLEHLO_BUILD_DIR "${STABLEHLO_DIR}/build")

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
