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

// Checks the shapes: w has one element per column of x, and y has the type of
// x. Dynamic sizes (?) are only known at runtime, so they are not compared
// here.
LogicalResult NormOp::verify() {
  RankedTensorType xType = getX().getType();
  RankedTensorType wType = getW().getType();
  RankedTensorType yType = getY().getType();

  if (xType.getRank() < 1)
    return emitOpError("x must have at least one dimension");
  if (wType.getRank() != 1)
    return emitOpError("w must be 1-D, but has rank ") << wType.getRank();
  if (wType.getElementType() != xType.getElementType())
    return emitOpError("w has element type ")
           << wType.getElementType() << ", but x has "
           << xType.getElementType();

  int64_t n = xType.getShape().back();
  int64_t wSize = wType.getDimSize(0);
  if (!ShapedType::isDynamic(n) && !ShapedType::isDynamic(wSize) && wSize != n)
    return emitOpError("w has ")
           << wSize << " elements, but rows of x have " << n;

  if (yType != xType)
    return emitOpError("result type ")
           << yType << " must match x type " << xType;

  return success();
}