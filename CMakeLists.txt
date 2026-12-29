cmake_minimum_required(VERSION 3.20)

project (MyMLIRProject LANGUAGES CXX)

set(STABLEHLO_DIR "/home/mcw/Netra/mlir_learning/stablehlo")
set(STABLEHLO_BUILD_DIR "${STABLEHLO_DIR}/build")
set(STABLEHLO_LLVM_BUILD_DIR "${STABLEHLO_DIR}/llvm-build")

set(LLVM_DIR "${STABLEHLO_LLVM_BUILD_DIR}/lib/cmake/llvm" CACHE PATH "LLVM CMake dir")
set(MLIR_DIR "${STABLEHLO_LLVM_BUILD_DIR}/lib/cmake/mlir" CACHE PATH "MLIR CMake dir")

find_package(MLIR REQUIRED CONFIG)

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")

set(MY_DIALECT_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set(MY_DIALECT_BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR})
set(MLIR_BINARY_DIR ${CMAKE_BINARY_DIR})

if (NOT DEFINED LLVM_TOOLS_DIR)
  set(LLVM_TOOLS_DIR ${LLVM_TOOLS_BINARY_DIR})
endif()

include(AddLLVM)
include(AddMLIR)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED YES)

# Adding StableHLO's source and build include include_directories
set(STABLEHLO_DIR "/home/mcw/Netra/mlir_learning/stablehlo")
set(STABLEHLO_BUILD_DIR "${STABLEHLO_DIR}/build")

include_directories(
    ${LLVM_INCLUDE_DIRS}
    ${MLIR_INCLUDE_DIRS}
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_BINARY_DIR}
    ${STABLEHLO_DIR}
    ${STABLEHLO_BUILD_DIR}
)

link_directories(${STABLEHLO_BUILD_DIR}/lib)

# dialect declarations and definitions
set(LLVM_TARGET_DEFINITIONS
    ${PROJECT_SOURCE_DIR}/include/MyDialect/MyDialect.td
)

mlir_tablegen(MyDialect.h.inc -gen-dialect-decls)
mlir_tablegen(MyDialect.cpp.inc -gen-dialect-defs)
add_public_tablegen_target(MyDialectDialectIncGen)

# operation declarations and definitions
set(LLVM_TARGET_DEFINITIONS
    ${PROJECT_SOURCE_DIR}/include/MyDialect/MyOps.td
)

mlir_tablegen(MyOps.h.inc -gen-op-decls)
mlir_tablegen(MyOps.cpp.inc -gen-op-defs)
add_public_tablegen_target(MyDialectOpsIncGen)

# pattern rewrite - only .inc since it is an internal implementation
# and everything is defined in a single file

set(LLVM_TARGET_DEFINITIONS ${PROJECT_SOURCE_DIR}/include/MyDialect/MyDialectToTosa.td)
mlir_tablegen(LowerToTosa.inc -gen-rewriters)
add_public_tablegen_target(MyDialectLowerToTosaIncGen)

set(LLVM_TARGET_DEFINITIONS ${PROJECT_SOURCE_DIR}/include/MyDialect/FuseAddMul.td)
mlir_tablegen(FuseAddMul.inc -gen-rewriters)
add_public_tablegen_target(FuseAddMulIncGen)

# canonicalization add-mul inc generation
set(LLVM_TARGET_DEFINITIONS ${PROJECT_SOURCE_DIR}/include/MyDialect/CanonAddMul.td)
mlir_tablegen(CanonAddMul.h.inc -gen-pass-decls -name MyDialect)
add_public_tablegen_target(CanonAddMulIncGen)

# build custom dialect library
add_library(MyDialect
    lib/MyDialect.cpp
    lib/MyOps.cpp
    lib/LowerToTosa.cpp
    lib/FuseAddMul.cpp
    lib/CanonAddMul.cpp
    lib/LowerStablehloToMyDialect.cpp
)

add_dependencies(MyDialect
    MyDialectDialectIncGen
    MyDialectOpsIncGen
    MyDialectLowerToTosaIncGen
    FuseAddMulIncGen
    CanonAddMulIncGen
)

target_link_libraries(MyDialect PUBLIC 
    MLIRIR 
    MLIRPass 
    MLIRTransforms 
    MLIRTosaDialect
    # StableHLO dialect references 
    # Refer: ~/Netra/mlir_learning/stablehlo/stablehlo/dialect/CMakeLists.txt
    StablehloOps
    StablehloAssemblyFormat
    StablehloBase
    StablehloTypeInference
    Version
    MLIRArithDialect
    MLIRDataLayoutInterfaces
    MLIRInferTypeOpInterface
    MLIRIR
    MLIRQuantDialect
    MLIRShapeDialect
    MLIRSparseTensorDialect
    MLIRSupport
    MLIRTensorDialect
)

# build custom optimizer tool
add_executable(my-opt tools/my-opt.cpp)

target_compile_options(MyDialect PRIVATE -fno-rtti)
target_compile_options(my-opt PRIVATE -fno-rtti)

target_link_libraries(my-opt PRIVATE
    MyDialect
    MLIROptLib
    MLIRFuncDialect
    MLIRTosaDialect
)

add_subdirectory(test)