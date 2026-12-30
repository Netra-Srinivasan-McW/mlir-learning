# build custom optimizer tool
add_executable(my-opt my-opt.cpp)

target_compile_options(my-opt PRIVATE -fno-rtti)

target_link_libraries(my-opt PRIVATE
    MyDialect
    MLIROptLib
    MLIRFuncDialect
    MLIRTosaDialect
    MLIRArithToLLVM
    MLIRFuncToLLVM
    MLIRReconcileUnrealizedCasts
)
