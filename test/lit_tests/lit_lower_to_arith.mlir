// RUN: my-opt %s --lower-mydialect-to-arith | FileCheck %s

// CHECK-LABEL: func.func @test_scalar_int
func.func @test_scalar_int(%a: i32, %b: i32) -> i32 {
  // CHECK: %[[C:.*]] = arith.constant 3 : i32
  // CHECK: %[[S:.*]] = arith.addi %arg0, %arg1 : i32
  // CHECK: %[[M:.*]] = arith.muli %[[S]], %[[C]] : i32
  // CHECK: return %[[M]] : i32
  %c = mydialect.const 3 : i32 -> i32
  %s = mydialect.sum input1 = %a : i32, input2 = %b : i32 -> i32
  %m = mydialect.mul %s : i32, %c : i32 -> i32
  return %m : i32
}

// CHECK-LABEL: func.func @test_scalar_float_fused
func.func @test_scalar_float_fused(%a: f32, %b: f32, %c: f32) -> f32 {
  // CHECK: %[[ADD:.*]] = arith.addf %arg0, %arg1 : f32
  // CHECK: %[[MUL:.*]] = arith.mulf %[[ADD]], %arg2 : f32
  // CHECK: return %[[MUL]] : f32
  %f = mydialect.fused_add_mul %a : f32, %b : f32, %c : f32 -> f32
  return %f : f32
}