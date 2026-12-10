// RUN: stablehlo-translate --interpret -split-input-file %s

func.func @addcmul_op_test_si32() {
  %input = stablehlo.constant dense<[1, 2, 3]> : tensor<3xi32>
  %t1 = stablehlo.constant dense<[4, 5, 6]> : tensor<3xi32>
  %t2 = stablehlo.constant dense<[2, -1, 0]> : tensor<3xi32>
  %val = stablehlo.constant dense<2> : tensor<i32>
  %result = "stablehlo.addcmul"(%val, %input, %t1, %t2) : (tensor<i32>, tensor<3xi32>, tensor<3xi32>, tensor<3xi32>) -> tensor<3xi32>
  check.expect_eq_const %result, dense<[17, -8, 3]> : tensor<3xi32>
  func.return
}

// -----

func.func @addcmul_op_test_f32() {
  %input = stablehlo.constant dense<[1.0, 2.0]> : tensor<2xf32>
  %t1 = stablehlo.constant dense<[0.5, 1.5]> : tensor<2xf32>
  %t2 = stablehlo.constant dense<[4.0, -2.0]> : tensor<2xf32>
  %val = stablehlo.constant dense<0.5> : tensor<f32>
  %result = "stablehlo.addcmul"(%val, %input, %t1, %t2) : (tensor<f32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
  check.expect_almost_eq_const %result, dense<[2.0, 0.5]> : tensor<2xf32>
  func.return
}