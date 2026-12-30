# RUN: %python %s 2>&1 | FileCheck %s
import sys

# CHECK: === Testing mlir_mydialect ===
print("=== Testing mlir_mydialect ===", file=sys.stderr)

import mlir_mydialect.ir as ir
from mlir_mydialect.dialects import mydialect

# Lazy registration (load=False): dialects are registered, loaded on demand by parse()
with ir.Context() as ctx:
    mydialect.register_dialects(ctx, load=False)
    module_lazy = ir.Module.parse(
        """
        func.func @lazy_test(%a: i32, %b: i32) -> i32 {
          %c = arith.constant 2 : i32
          %k = mydialect.const 3 : i32 -> i32
          %s = mydialect.sum input1 = %a : i32, input2 = %c : i32 -> i32
          %p = mydialect.mul %s : i32, %k : i32 -> i32
          %f = mydialect.fused_add_mul %a : i32, %b : i32, %c : i32 -> i32
          return %f : i32
        }
        """
    )
    assert module_lazy.operation.verify()
    # CHECK-LABEL: func.func @lazy_test
    # CHECK: arith.constant 2 : i32
    # CHECK: mydialect.const 3 : i32 -> i32
    # CHECK: mydialect.sum input1 = %arg0 : i32, input2 = %c2_i32 : i32 -> i32
    # CHECK: mydialect.mul %{{.*}} : i32, %{{.*}} : i32 -> i32
    # CHECK: mydialect.fused_add_mul %arg0 : i32, %arg1 : i32, %c2_i32 : i32 -> i32
    print(module_lazy, file=sys.stderr)

# Eager registration (load=True): dialects are loaded into the Context immediately
with ir.Context() as ctx:
    mydialect.register_dialects(ctx, load=True)
    module_eager = ir.Module.parse(
        """
        %0 = mydialect.const 1.5 : f32 -> f32
        %1 = mydialect.sum input1 = %0 : f32, input2 = %0 : f32 {contract} -> f32
        """
    )
    assert module_eager.operation.verify()
    # CHECK: mydialect.const 1.500000e+00 : f32 -> f32
    # CHECK: mydialect.sum input1 = %{{.*}} : f32, input2 = %{{.*}} : f32 {contract} -> f32
    print(module_eager, file=sys.stderr)

# Nanobind domain isolation check (only runs if upstream `mlir` is also on PYTHONPATH)
# CHECK-NOT: RuntimeWarning: nanobind: type '{{.*}}' was already registered!
try:
    import mlir.ir  # noqa: F401
except ModuleNotFoundError:
    pass
