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
        