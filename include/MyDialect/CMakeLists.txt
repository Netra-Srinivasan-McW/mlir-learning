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
