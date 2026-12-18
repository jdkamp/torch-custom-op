#include "Rms/RmsDialect.h"
#include "Rms/RmsOps.h"

#include "mlir/IR/Builders.h"

using namespace mlir;
using namespace mlir::rms;

// Generated definitions of the RmsDialect members (constructor, ...).
#include "Rms/RmsOpsDialect.cpp.inc"

// Generated definitions of the ops (parser, printer, getters, ...).
#define GET_OP_CLASSES
#include "Rms/RmsOps.cpp.inc"

// Called once when the dialect is loaded: registers all ops from RmsOps.td.
void RmsDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "Rms/RmsOps.cpp.inc"
      >();
}

// Checks shared by both ops: w has one element per column of x and the same
// element type. Dynamic sizes (?) are only known at runtime, so they are not
// compared here.
static LogicalResult verifyInputs(Operation *op, RankedTensorType xType,
                                  RankedTensorType wType) {
  if (xType.getRank() < 1)
    return op->emitOpError("x must have at least one dimension");
  if (wType.getRank() != 1)
    return op->emitOpError("w must be 1-D, but has rank ") << wType.getRank();
  if (wType.getElementType() != xType.getElementType())
    return op->emitOpError("w has element type ")
           << wType.getElementType() << ", but x has "
           << xType.getElementType();

  int64_t n = xType.getShape().back();
  int64_t wSize = wType.getDimSize(0);
  if (!ShapedType::isDynamic(n) && !ShapedType::isDynamic(wSize) && wSize != n)
    return op->emitOpError("w has ")
           << wSize << " elements, but rows of x have " << n;

  return success();
}

// y has the type of x.
LogicalResult NormOp::verify() {
  RankedTensorType xType = getX().getType();
  RankedTensorType yType = getY().getType();

  if (failed(verifyInputs(*this, xType, getW().getType())))
    return failure();
  if (yType != xType)
    return emitOpError("result type ")
           << yType << " must match x type " << xType;

  return success();
}

// g and grad_x have the type of x, grad_w has the type of w.
LogicalResult NormGradOp::verify() {
  RankedTensorType xType = getX().getType();
  RankedTensorType wType = getW().getType();

  if (failed(verifyInputs(*this, xType, wType)))
    return failure();
  if (getG().getType() != xType)
    return emitOpError("g type must have same shape and element type as x");
  if (getGradX().getType() != xType)
    return emitOpError("grad_x type must have same shape and element type as x");
  if (getGradW().getType() != wType)
    return emitOpError("grad_w type must have same shape and element type as w");

  return success();
}
