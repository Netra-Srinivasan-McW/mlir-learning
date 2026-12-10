#ifndef CANONADDMUL_PASS
#define CANONADDMUL_PASS

include "mlir/Pass/PassBase.td"

def CanonAddMul : Pass<"canon-add-mul", "mlir::ModuleOp"> {
    let summary = "Canonicalize ax+ay = a(x+y)";
    let description = [{
        Canonicalizes operation ax+ay by replacing with a(x+y)
    }];
}

#endif // CANONADDMUL_PASS
