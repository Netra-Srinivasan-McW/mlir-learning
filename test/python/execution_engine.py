# Refer: llvm-project/mlir/test/python/execution_engine.py
import ctypes
import mlir_mydialect.ir as ir
from mlir_mydialect.dialects import mydialect
from mlir_mydialect.passmanager import PassManager
from mlir_mydialect.execution_engine import ExecutionEngine

with ir.Context() as ctx:
    mydialect.register_dialects(ctx, load=True)

    # Note `llvm.emit_c_interface` so ExecutionEngine can invoke @compute
    module = ir.Module.parse("""
      func.func @compute(%a: f32, %b: f32, %c: f32) -> f32 attributes { llvm.emit_c_interface } {
        %0 = mydialect.fused_add_mul %a : f32, %b : f32, %c : f32 -> f32
        return %0 : f32
      }
    """)

    # Lower: mydialect -> arith -> llvm
    PassManager.parse(
        "builtin.module("
        "lower-mydialect-to-arith,"
        "convert-func-to-llvm,"
        "convert-arith-to-llvm,"
        "reconcile-unrealized-casts)"
    ).run(module.operation)

    assert module.operation.verify()
    print(module)  # Now pure `llvm` dialect IR

    # JIT compile & run
    ee = ExecutionEngine(module)
    c_float_p = ctypes.c_float * 1
    a = c_float_p(1.5)
    b = c_float_p(2.5)
    c = c_float_p(3.0)
    res = c_float_p(0.0)

    ee.invoke("compute", a, b, c, res)
    print("Output:", res[0])  # (1.5 + 2.5) * 3.0 = 12.0
