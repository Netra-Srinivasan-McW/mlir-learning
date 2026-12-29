// 1. Dense 2D float tensor
func.func @test_dense_f32() -> tensor<2x2xf32> {
  %0 = stablehlo.constant dense<[[0.0, 1.0], [2.0, 3.0]]> : tensor<2x2xf32>
  return %0 : tensor<2x2xf32>
}

// 2. Dense integer tensor
func.func @test_dense_i32() -> tensor<2x3xi32> {
  %0 = stablehlo.constant dense<[[1, 2, 3], [4, 5, 6]]> : tensor<2x3xi32>
  return %0 : tensor<2x3xi32>
}

// 3. Boolean tensor
func.func @test_dense_i1() -> tensor<2xi1> {
  %0 = stablehlo.constant dense<[true, false]> : tensor<2xi1>
  return %0 : tensor<2xi1>
}

// 4. 0-D scalar tensor
func.func @test_scalar_tensor() -> tensor<f32> {
  %0 = stablehlo.constant dense<3.5> : tensor<f32>
  return %0 : tensor<f32>
}

// 5. Splat dense tensor (all elements equal)
func.func @test_splat() -> tensor<4x4xf32> {
  %0 = stablehlo.constant dense<7.0> : tensor<4x4xf32>
  return %0 : tensor<4x4xf32>
}

// 6. Complex tensor
func.func @test_complex() -> tensor<2xcomplex<f32>> {
  %0 = stablehlo.constant dense<[(1.0, 2.0), (3.0, -4.0)]> : tensor<2xcomplex<f32>>
  return %0 : tensor<2xcomplex<f32>>
}

// 7. Constant with discardable attributes
func.func @test_discardable_attr() -> tensor<2xf32> {
  %0 = stablehlo.constant {debug_tag = "weights"} dense<[1.0, 2.0]> : tensor<2xf32>
  return %0 : tensor<2xf32>
}

// 8. SparseElementsAttr
func.func @test_sparse() -> tensor<3x3xi32> {
  %0 = stablehlo.constant sparse<[[0, 1], [2, 0]], [5, 9]> : tensor<3x3xi32>
  return %0 : tensor<3x3xi32>
}

// Input dtype == quantized storage data type
func.func @test_quantized() -> tensor<2x!quant.uniform<i8:f32, 2.000000e+00:15>> {
  %0 = "stablehlo.constant"() {value = dense<[1, 2]> : tensor<2xi8>} : () -> tensor<2x!quant.uniform<i8:f32, 2.000000e+00:15>>
  return %0 : tensor<2x!quant.uniform<i8:f32, 2.000000e+00:15>>
}