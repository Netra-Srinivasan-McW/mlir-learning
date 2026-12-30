add_mlir_public_c_api_library(MyDialectCAPI
    Dialects.cpp
    Passes.cpp
    # link_libs public calls public which is linked in lib/mydialect/CMakeLists.txt
    LINK_LIBS PUBLIC
    MyDialect
    MLIRIR 
    MLIRPass 
    MLIRTransforms
    # used in lib/CAPI/Dialects.cpp
    MLIRBufferizationBufferizableOpInterfaceImpl
    MLIRArithBufferizableOpInterfaceImpl
    MLIRTosaDialect
    MLIRArithDialect
    MLIRFuncDialect
    MLIRDataLayoutInterfaces
    MLIRInferTypeOpInterface
    MLIRIR
    MLIRSupport
)