// RUN: my-opt %s --lower-stablehlo-to-mydialect | FileCheck %s

// CHECK-LABEL: func.func @test_dense_f32
func.func @test_dense_f32() -> tensor<2x2xf32> {
  // CHECK: %[[C:.*]] = mydialect.const dense<{{\[\[}}0.000000e+00, 1.000000e+00{{\]}}, {{\[}}2.000000e+00, 3.000000e+00{{\]\]}}> : tensor<2x2xf32> -> tensor<2x2xf32>
  // CHECK: return %[[C]] : tensor<2x2xf32>
  %0 = stablehlo.constant dense<[[0.0, 1.0], [2.0, 3.0]]> : tensor<2x2xf32>
  return %0 : tensor<2x2xf32>
}

// CHECK-LABEL: func.func @test_dense_i32
func.func @test_dense_i32() -> tensor<2x3xi32> {
  // CHECK: mydialect.const dense<{{\[\[}}1, 2, 3{{\]}}, {{\[}}4, 5, 6{{\]\]}}> : tensor<2x3xi32> -> tensor<2x3xi32>
  %0 = stablehlo.constant dense<[[1, 2, 3], [4, 5, 6]]> : tensor<2x3xi32>
  return %0 : tensor<2x3xi32>
}

// CHECK-LABEL: func.func @test_dense_i1
func.func @test_dense_i1() -> tensor<2xi1> {
  // CHECK: mydialect.const dense<[true, false]> : tensor<2xi1> -> tensor<2xi1>
  %0 = stablehlo.constant dense<[true, false]> : tensor<2xi1>
  return %0 : tensor<2xi1>
}

// CHECK-LABEL: func.func @test_scalar_tensor
func.func @test_scalar_tensor() -> tensor<f32> {
  // CHECK: mydialect.const dense<3.500000e+00> : tensor<f32> -> tensor<f32>
  %0 = stablehlo.constant dense<3.5> : tensor<f32>
  return %0 : tensor<f32>
}

// CHECK-LABEL: func.func @test_splat
func.func @test_splat() -> tensor<4x4xf32> {
  // CHECK: mydialect.const dense<7.000000e+00> : tensor<4x4xf32> -> tensor<4x4xf32>
  %0 = stablehlo.constant dense<7.0> : tensor<4x4xf32>
  return %0 : tensor<4x4xf32>
}

// CHECK-LABEL: func.func @test_complex
func.func @test_complex() -> tensor<2xcomplex<f32>> {
  // CHECK: mydialect.const dense<[(1.000000e+00,2.000000e+00), (3.000000e+00,-4.000000e+00)]> : tensor<2xcomplex<f32>> -> tensor<2xcomplex<f32>>
  %0 = stablehlo.constant dense<[(1.0, 2.0), (3.0, -4.0)]> : tensor<2xcomplex<f32>>
  return %0 : tensor<2xcomplex<f32>>
}

// CHECK-LABEL: func.func @test_discardable_attr
func.func @test_discardable_attr() -> tensor<2xf32> {
  // CHECK: mydialect.const dense<[1.000000e+00, 2.000000e+00]> : tensor<2xf32> {debug_tag = "weights"} -> tensor<2xf32>
  %0 = stablehlo.constant {debug_tag = "weights"} dense<[1.0, 2.0]> : tensor<2xf32>
  return %0 : tensor<2xf32>
}

// CHECK-LABEL: func.func @test_sparse
func.func @test_sparse() -> tensor<3x3xi32> {
  // CHECK: mydialect.const sparse<{{\[\[}}0, 1{{\]}}, {{\[}}2, 0{{\]\]}}, [5, 9]> : tensor<3x3xi32> -> tensor<3x3xi32>
  %0 = stablehlo.constant sparse<[[0, 1], [2, 0]], [5, 9]> : tensor<3x3xi32>
  return %0 : tensor<3x3xi32>
}
