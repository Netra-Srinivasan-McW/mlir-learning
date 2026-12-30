#ifndef MYDIALECT_PASSES_H
#define MYDIALECT_PASSES_H

#include <memory>

#include "mlir/Pass/Pass.h"
#include "mlir/IR/PatternMatch.h"

namespace mlir {
class Pass;

namespace mydialect {
// unique ptr for automatic memory allocation and memory deletion
// pass creation initialization
std::unique_ptr<Pass> createLowerMyDialectToTosaPass();
std::unique_ptr<Pass> createFuseAddMulPass();
std::unique_ptr<Pass> createLowerStablehloToMyDialectPass();
std::unique_ptr<Pass> createLowerMyDialectToArithPass();

// Registers the pass flag '--lower-mydialect-to-tosa' in tools
void registerlowerMyDialectToTosaPass();

// Registers the pass flag '--fuse-add-mul' in tools
void registerFuseAddMulPass();

// Registers the pass flag '--lower-stablehlo-to-mydialect' in tools
void registerLowerStablehloToMyDialectPass();

// Pass 
// below emits the createCanonAddMul() and impl::CanonAddMulBase declaration
#define GEN_PASS_DECL_CANONADDMUL 
// below replaces PassWrapper, getArgument(), getDescription()
#define GEN_PASS_REGISTRATION
#include "CanonAddMul.h.inc" 
void populateCanonAddMulPatterns(RewritePatternSet &patterns);

void registerLowerMyDialectToArithPass();

} // namespace mydialect
} // namespace mlir

#endif // MYDIALECT_PASSES_H