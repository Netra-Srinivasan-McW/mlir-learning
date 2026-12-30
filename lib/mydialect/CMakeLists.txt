# build custom dialect library
add_library(MyDialect
    MyDialect.cpp
    MyOps.cpp
    LowerToTosa.cpp
    FuseAddMul.cpp
    CanonAddMul.cpp
    LowerStablehloToMyDialect.cpp
    LowerToArith.cpp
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
    MLIRBufferizationTransforms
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
    # below 3 stablehlo dependencies needed
    MLIRQuantDialect
    MLIRShapeDialect
    MLIRSparseTensorDialect
    MLIRIR
    MLIRSupport
    MLIRTensorDialect
)

target_compile_options(MyDialect PRIVATE -fno-rtti)
