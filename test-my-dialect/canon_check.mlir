// 1. Integer: all 4 commutative combinations (should all rewrite to a * (x + y))

func.func @int_ax_ay(%a: i32, %x: i32, %y: i32) -> i32 {
    %lhs = mydialect.mul %a : i32, %x : i32 -> i32
    %rhs = mydialect.mul %a : i32, %y : i32 -> i32
    %res = mydialect.sum input1 = %lhs : i32, input2 = %rhs : i32 -> i32
    return %res : i32
}

func.func @int_ax_ya(%a: i8, %x: i8, %y: i8) -> i8 {
    %lhs = mydialect.mul %a : i8, %x : i8 -> i8
    %rhs = mydialect.mul %y : i8, %a : i8 -> i8
    %res = mydialect.sum input1 = %lhs : i8, input2 = %rhs : i8 -> i8
    return %res : i8
}

func.func @int_xa_ay(%a: i64, %x: i64, %y: i64) -> i64 {
    %lhs = mydialect.mul %x : i64, %a : i64 -> i64
    %rhs = mydialect.mul %a : i64, %y : i64 -> i64
    %res = mydialect.sum input1 = %lhs : i64, input2 = %rhs : i64 -> i64
    return %res : i64
}

func.func @int_xa_ya(%a: i16, %x: i16, %y: i16) -> i16 {
    %lhs = mydialect.mul %x : i16, %a : i16 -> i16
    %rhs = mydialect.mul %y : i16, %a : i16 -> i16
    %res = mydialect.sum input1 = %lhs : i16, input2 = %rhs : i16 -> i16
    return %res : i16
}

// 2. Integer with constants (similar to fuse_check_int.mlir)
func.func @int_consts() -> i8 {
    %a = mydialect.const 5 : i8 -> i8
    %x = mydialect.const 20 : i8 -> i8
    %y = mydialect.const 2 : i8 -> i8

    %lhs = mydialect.mul %a : i8, %x : i8 -> i8
    %rhs = mydialect.mul %y : i8, %a : i8 -> i8
    %res = mydialect.sum input1 = %lhs : i8, input2 = %rhs : i8 -> i8
    return %res : i8
}

// 3. Float WITH {contract} on all 3 ops (should rewrite & preserve {contract})
func.func @float_with_contract(%a: f16, %x: f16, %y: f16) -> f16 {
    %lhs = mydialect.mul %a : f16, %x : f16 {contract} -> f16
    %rhs = mydialect.mul %y : f16, %a : f16 {contract} -> f16
    %res = mydialect.sum input1 = %lhs : f16, input2 = %rhs : f16 {contract} -> f16
    return %res : f16
}

// 4. Float WITHOUT {contract} on sum (should NOT rewrite)
func.func @float_missing_contract_sum(%a: f16, %x: f16, %y: f16) -> f16 {
    %lhs = mydialect.mul %a : f16, %x : f16 {contract} -> f16
    %rhs = mydialect.mul %a : f16, %y : f16 {contract} -> f16
    %res = mydialect.sum input1 = %lhs : f16, input2 = %rhs : f16 -> f16
    return %res : f16
}

// 5. Float WITHOUT {contract} on a mul (should NOT rewrite)
func.func @float_missing_contract_mul(%a: f16, %x: f16, %y: f16) -> f16 {
    %lhs = mydialect.mul %a : f16, %x : f16 {contract} -> f16
    %rhs = mydialect.mul %a : f16, %y : f16 -> f16
    %res = mydialect.sum input1 = %lhs : f16, input2 = %rhs : f16 {contract} -> f16
    return %res : f16
}

// 6. Multi-use: lhsMul is also returned (should NOT rewrite)
func.func @negative_multi_use(%a: i32, %x: i32, %y: i32) -> (i32, i32) {
    %lhs = mydialect.mul %a : i32, %x : i32 -> i32
    %rhs = mydialect.mul %a : i32, %y : i32 -> i32
    %res = mydialect.sum input1 = %lhs : i32, input2 = %rhs : i32 -> i32
    return %res, %lhs : i32, i32
}

// 7. No common operand: a*x + b*y (should NOT rewrite)
func.func @negative_no_common(%a: i32, %b: i32, %x: i32, %y: i32) -> i32 {
    %lhs = mydialect.mul %a : i32, %x : i32 -> i32
    %rhs = mydialect.mul %b : i32, %y : i32 -> i32
    %res = mydialect.sum input1 = %lhs : i32, input2 = %rhs : i32 -> i32
    return %res : i32
}

// 8. Same non-constant MulOp used twice: t + t (should NOT rewrite)
func.func @negative_same_non_const_mul(%a: i32, %x: i32) -> i32 {
    %t = mydialect.mul %a : i32, %x : i32 -> i32
    %res = mydialect.sum input1 = %t : i32, input2 = %t : i32 -> i32
    return %res : i32
}

// 9. Same constant MulOp used twice: (3*a) + (3*a)
//    (rewrites to a*(3+3) if m_Constant() is replaced with ConstantOp check)
func.func @same_const_mul(%a: i32) -> i32 {
    %c3 = mydialect.const 3 : i32 -> i32
    %t = mydialect.mul %c3 : i32, %a : i32 -> i32
    %res = mydialect.sum input1 = %t : i32, input2 = %t : i32 -> i32
    return %res : i32
}