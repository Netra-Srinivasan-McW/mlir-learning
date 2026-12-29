// 1. End-to-end: constant + add (2D float)
func.func @test_const_and_add_f32() -> tensor<2x2xf32> {
  %0 = stablehlo.constant dense<[[1.0, 2.0], [3.0, 4.0]]> : tensor<2x2xf32>
  %1 = stablehlo.constant dense<5.0> : tensor<2x2xf32>
  %2 = stablehlo.add %0, %1 : tensor<2x2xf32>
  return %2 : tensor<2x2xf32>
}

// 2. Integer tensor add
func.func @test_add_i32(%arg0: tensor<4xi32>, %arg1: tensor<4xi32>) -> tensor<4xi32> {
  %0 = stablehlo.add %arg0, %arg1 : tensor<4xi32>
  return %0 : tensor<4xi32>
}

// 3. 0-D scalar tensor constant + add
func.func @test_scalar_tensor_add() -> tensor<f32> {
  %0 = stablehlo.constant dense<2.5> : tensor<f32>
  %1 = stablehlo.constant dense<1.5> : tensor<f32>
  %2 = stablehlo.add %0, %1 : tensor<f32>
  return %2 : tensor<f32>
}

// 4. Dynamic-shaped ranked tensor add
func.func @test_dynamic_shape_add(%arg0: tensor<?x4xf32>, %arg1: tensor<?x4xf32>) -> tensor<?x4xf32> {
  %0 = stablehlo.add %arg0, %arg1 : tensor<?x4xf32>
  return %0 : tensor<?x4xf32>
}

// 5. Complex tensor constant + add
func.func @test_complex_add() -> tensor<2xcomplex<f32>> {
  %0 = stablehlo.constant dense<[(1.0, 2.0), (3.0, 4.0)]> : tensor<2xcomplex<f32>>
  %1 = stablehlo.constant dense<[(0.5, -1.0), (1.0, 0.0)]> : tensor<2xcomplex<f32>>
  %2 = stablehlo.add %0, %1 : tensor<2xcomplex<f32>>
  return %2 : tensor<2xcomplex<f32>>
}

// 6. Quantized constant + quantized add (matching quantization params)
func.func @test_quantized_const_add() -> tensor<2x!quant.uniform<i8:f32, 2.000000e+00:15>> {
  %0 = "stablehlo.constant"() {value = dense<[1, 2]> : tensor<2xi8>} : () -> tensor<2x!quant.uniform<i8:f32, 2.000000e+00:15>>
  %1 = "stablehlo.constant"() {value = dense<[3, 4]> : tensor<2xi8>} : () -> tensor<2x!quant.uniform<i8:f32, 2.000000e+00:15>>
  %2 = stablehlo.add %0, %1 : tensor<2x!quant.uniform<i8:f32, 2.000000e+00:15>>
  return %2 : tensor<2x!quant.uniform<i8:f32, 2.000000e+00:15>>
}

// 7. Sparse constant + add
func.func @test_sparse_const_add() -> tensor<3x3xi32> {
  %0 = stablehlo.constant sparse<[[0, 1], [2, 0]], [5, 9]> : tensor<3x3xi32>
  %1 = stablehlo.constant dense<1> : tensor<3x3xi32>
  %2 = stablehlo.add %0, %1 : tensor<3x3xi32>
  return %2 : tensor<3x3xi32>
}

// 8. Discardable attributes preserved on both const and add
func.func @test_discardable_attrs(%arg0: tensor<2xf32>) -> tensor<2xf32> {
  %0 = stablehlo.constant {tag = "c0"} dense<[1.0, 2.0]> : tensor<2xf32>
  %1 = stablehlo.add %0, %arg0 {tag = "add0"} : tensor<2xf32>
  return %1 : tensor<2xf32>
}