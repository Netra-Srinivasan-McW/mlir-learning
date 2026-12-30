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

# (Optional) adds check-mydialect-lit_tests and check-mydialect-python test execution targets
# binary_dir passes the build folder so that lit.site.cfg.py can find the tools and python modules 
# before calling lit.cfg.py (to assign folder routes to Variables in CMakeLists)
add_lit_testsuites(MYDIALECT ${CMAKE_CURRENT_SOURCE_DIR}
        BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${MYDIALECT_TEST_DEPENDS})
