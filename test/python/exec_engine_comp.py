# Refer: llvm-project/mlir/test/python/execution_engine.py (for llvm execution)
# run with torch-mlir-venv for comp check
# command : PYTHONPATH="/home/mcw/Netra/mlir_learning/my-dialect/build/python_packages/mydialect" /home/mcw/Netra/miniconda3/envs/torch-mlir-venv/bin/python test/python/exec_engine_comp.py
import ctypes
import numpy as np
import torch
import torch.nn as nn

import mlir_mydialect.ir as ir
from mlir_mydialect.dialects import mydialect
from mlir_mydialect.passmanager import PassManager
from mlir_mydialect.execution_engine import ExecutionEngine


# torch output comparison
class FuseAddMulModel(nn.Module):
    def forward(self, a, b, c):
        return (a + b) * c


a_val, b_val, c_val = 1.5, 2.5, 3.0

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
    a = c_float_p(a_val)
    b = c_float_p(b_val)
    c = c_float_p(c_val)
    res = c_float_p(0.0)

    ee.invoke("compute", a, b, c, res)
    llvm_out = np.float32(res[0])

# compare with torch
model = FuseAddMulModel()
torch_out = model(
    torch.tensor(a_val, dtype=torch.float32),
    torch.tensor(b_val, dtype=torch.float32),
    torch.tensor(c_val, dtype=torch.float32),
).detach().numpy()

print("Torch output:", torch_out)
print("LLVM  output:", llvm_out)

np.testing.assert_allclose(llvm_out, torch_out, rtol=1e-5, atol=1e-5)
print("MATCH OK!")