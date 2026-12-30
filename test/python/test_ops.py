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
