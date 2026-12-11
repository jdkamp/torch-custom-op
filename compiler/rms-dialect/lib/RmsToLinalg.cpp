// The rms-to-linalg pass: rewrites rms.norm into two linalg.generic ops.
#include "Rms/RmsOps.h"
#include "Rms/RmsPasses.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::rms {
#define GEN_PASS_DEF_RMSTOLINALG
#include "Rms/RmsPasses.h.inc"
} // namespace mlir::rms

using namespace mlir;
using namespace mlir::rms;

namespace {

// Rewrites one rms.norm. For x of shape (d0, ..., dk) the reduction runs over
// the last dimension dk, so "row" means all dimensions except the last one.
struct NormOpLowering : OpRewritePattern<NormOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(NormOp op, PatternRewriter &rewriter) const override {
    RankedTensorType xType = op.getX().getType();
    if (!xType.hasStaticShape())
      return rewriter.notifyMatchFailure(op, "dynamic shapes are not supported");

    Location loc = op.getLoc();
    Type elemType = xType.getElementType();
    // Math type: f16 and bf16 are computed in f32, wider types in their own type.
    Type accType = elemType.getIntOrFloatBitWidth() < 32
                       ? Type(rewriter.getF32Type())
                       : elemType;
    // Convert between the element type and the math type. No-ops for f32.
    auto ext = [&](OpBuilder &b, Location l, Value v) -> Value {
      return accType == elemType ? v : arith::ExtFOp::create(b, l, accType, v);
    };
    auto trunc = [&](OpBuilder &b, Location l, Value v) -> Value {
      return accType == elemType ? v : arith::TruncFOp::create(b, l, elemType, v);
    };
    ArrayRef<int64_t> shape = xType.getShape();
    unsigned rank = xType.getRank();

    // Indexing maps.
    AffineMap id = rewriter.getMultiDimIdentityMap(rank);
    AffineMap row = id.dropResult(rank - 1);
    AffineMap col = AffineMap::get(rank, 0, rewriter.getAffineDimExpr(rank - 1),
                                   rewriter.getContext());
    SmallVector<utils::IteratorType> parallel(rank, utils::IteratorType::parallel);
    SmallVector<utils::IteratorType> reduceLast = parallel;
    reduceLast.back() = utils::IteratorType::reduction;

    // Constants in the math type (f32 for f16 and bf16).
    auto constant = [&](double v) -> Value {
      return arith::ConstantOp::create(rewriter, loc,
                                       rewriter.getFloatAttr(accType, v));
    };
    Value zero = constant(0.0);
    Value n = constant(static_cast<double>(shape.back()));
    Value eps = constant(op.getEpsAttr().getValueAsDouble());

    // Part 1, "sumsq": sum of squares per row (a reduction).
    auto rowType = RankedTensorType::get(shape.drop_back(), accType);
    Value e0 = tensor::EmptyOp::create(rewriter, loc, rowType.getShape(), accType);
    Value acc = linalg::FillOp::create(rewriter, loc, zero, e0).getResult(0);
    auto sumsq = linalg::GenericOp::create(
        rewriter, loc, TypeRange{rowType}, ValueRange{op.getX()},
        ValueRange{acc}, ArrayRef<AffineMap>{id, row}, reduceLast,
        [&](OpBuilder &b, Location l, ValueRange args) {
          // args = (x element, running sum)
          Value xv = ext(b, l, args[0]);
          Value sq = arith::MulFOp::create(b, l, xv, xv);
          Value s = arith::AddFOp::create(b, l, args[1], sq);
          linalg::YieldOp::create(b, l, s);
        });
    sumsq->setAttr("rms.part", rewriter.getStringAttr("sumsq"));

    // Part 2, "normalize": y = w * x * rsqrt(ss / n + eps) (elementwise).
    Value e1 = tensor::EmptyOp::create(rewriter, loc, shape, elemType);
    auto normalize = linalg::GenericOp::create(
        rewriter, loc, TypeRange{xType},
        ValueRange{op.getX(), sumsq.getResult(0), op.getW()}, ValueRange{e1},
        ArrayRef<AffineMap>{id, row, col, id}, parallel,
        [&](OpBuilder &b, Location l, ValueRange args) {
          // args = (x element, row sum, w element, output element)
          Value mean = arith::DivFOp::create(b, l, args[1], n);
          Value v = arith::AddFOp::create(b, l, mean, eps);
          Value inv = math::RsqrtOp::create(b, l, v);
          Value xh = arith::MulFOp::create(b, l, ext(b, l, args[0]), inv);
          Value r = arith::MulFOp::create(b, l, xh, ext(b, l, args[2]));
          linalg::YieldOp::create(b, l, trunc(b, l, r));
        });
    normalize->setAttr("rms.part", rewriter.getStringAttr("normalize"));

    rewriter.replaceOp(op, normalize.getResult(0));
    return success();
  }
};

struct RmsToLinalg : rms::impl::RmsToLinalgBase<RmsToLinalg> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<NormOpLowering>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace