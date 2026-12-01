// RUN: my-opt %s --canon-add-mul | FileCheck %s

// 1. Integer: all 4 commutative forms rewrite to sum -> mul

// CHECK-LABEL: func.func @int_ax_ay
// CHECK:       mydialect.sum
// CHECK-NEXT:  mydialect.mul
func.func @int_ax_ay(%a: i32, %x: i32, %y: i32) -> i32 {
    %lhs = mydialect.mul %a : i32, %x : i32 -> i32
    %rhs = mydialect.mul %a : i32, %y : i32 -> i32
    %res = mydialect.sum input1 = %lhs : i32, input2 = %rhs : i32 -> i32
    return %res : i32
}

// CHECK-LABEL: func.func @int_ax_ya
// CHECK:       mydialect.sum
// CHECK-NEXT:  mydialect.mul
func.func @int_ax_ya(%a: i32, %x: i32, %y: i32) -> i32 {
    %lhs = mydialect.mul %a : i32, %x : i32 -> i32
    %rhs = mydialect.mul %y : i32, %a : i32 -> i32
    %res = mydialect.sum input1 = %lhs : i32, input2 = %rhs : i32 -> i32
    return %res : i32
}

// CHECK-LABEL: func.func @int_xa_ay
// CHECK:       mydialect.sum
// CHECK-NEXT:  mydialect.mul
func.func @int_xa_ay(%a: i32, %x: i32, %y: i32) -> i32 {
    %lhs = mydialect.mul %x : i32, %a : i32 -> i32
    %rhs = mydialect.mul %a : i32, %y : i32 -> i32
    %res = mydialect.sum input1 = %lhs : i32, input2 = %rhs : i32 -> i32
    return %res : i32
}

// CHECK-LABEL: func.func @int_xa_ya
// CHECK:       mydialect.sum
// CHECK-NEXT:  mydialect.mul
func.func @int_xa_ya(%a: i32, %x: i32, %y: i32) -> i32 {
    %lhs = mydialect.mul %x : i32, %a : i32 -> i32
    %rhs = mydialect.mul %y : i32, %a : i32 -> i32
    %res = mydialect.sum input1 = %lhs : i32, input2 = %rhs : i32 -> i32
    return %res : i32
}

// 2. Float: requires {contract} on all ops and preserves it

// CHECK-LABEL: func.func @float_with_contract
// CHECK:       mydialect.sum {{.*}} {contract}
// CHECK-NEXT:  mydialect.mul {{.*}} {contract}
func.func @float_with_contract(%a: f16, %x: f16, %y: f16) -> f16 {
    %lhs = mydialect.mul %a : f16, %x : f16 {contract} -> f16
    %rhs = mydialect.mul %y : f16, %a : f16 {contract} -> f16
    %res = mydialect.sum input1 = %lhs : f16, input2 = %rhs : f16 {contract} -> f16
    return %res : f16
}

// CHECK-LABEL: func.func @float_missing_contract
// CHECK:       mydialect.mul
// CHECK-NEXT:  mydialect.mul
// CHECK-NEXT:  mydialect.sum
func.func @float_missing_contract(%a: f16, %x: f16, %y: f16) -> f16 {
    %lhs = mydialect.mul %a : f16, %x : f16 {contract} -> f16
    %rhs = mydialect.mul %a : f16, %y : f16 {contract} -> f16
    %res = mydialect.sum input1 = %lhs : f16, input2 = %rhs : f16 -> f16
    return %res : f16
}

// 3. Negative cases: multi-use, no common operand, same non-const mul

// CHECK-LABEL: func.func @multi_use
// CHECK:       mydialect.mul
// CHECK-NEXT:  mydialect.mul
// CHECK-NEXT:  mydialect.sum
func.func @multi_use(%a: i32, %x: i32, %y: i32) -> (i32, i32) {
    %lhs = mydialect.mul %a : i32, %x : i32 -> i32
    %rhs = mydialect.mul %a : i32, %y : i32 -> i32
    %res = mydialect.sum input1 = %lhs : i32, input2 = %rhs : i32 -> i32
    return %res, %lhs : i32, i32
}

// CHECK-LABEL: func.func @no_common
// CHECK:       mydialect.mul
// CHECK-NEXT:  mydialect.mul
// CHECK-NEXT:  mydialect.sum
func.func @no_common(%a: i32, %b: i32, %x: i32, %y: i32) -> i32 {
    %lhs = mydialect.mul %a : i32, %x : i32 -> i32
    %rhs = mydialect.mul %b : i32, %y : i32 -> i32
    %res = mydialect.sum input1 = %lhs : i32, input2 = %rhs : i32 -> i32
    return %res : i32
}

// CHECK-LABEL: func.func @same_non_const_mul
// CHECK:       mydialect.mul
// CHECK-NEXT:  mydialect.sum
func.func @same_non_const_mul(%a: i32, %x: i32) -> i32 {
    %t = mydialect.mul %a : i32, %x : i32 -> i32
    %res = mydialect.sum input1 = %t : i32, input2 = %t : i32 -> i32
    return %res : i32
}