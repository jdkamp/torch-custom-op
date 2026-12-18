// The rms-to-linalg pass: rewrites rms.norm and rms.norm_grad into
// linalg.generic ops.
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

// Converts a float value to the given type. No-op if it already has that type.
static Value convertFloat(OpBuilder &b, Location loc, Value v, Type to) {
  unsigned from = v.getType().getIntOrFloatBitWidth();
  unsigned width = to.getIntOrFloatBitWidth();
  if (from < width)
    return arith::ExtFOp::create(b, loc, to, v);
  if (from > width)
    return arith::TruncFOp::create(b, loc, to, v);
  return v;
}

// Rewrites one rms.norm_grad, see RmsOps.td for the formulas. "row" means all
// dimensions except the last one, like in NormOpLowering.
struct NormGradOpLowering : OpRewritePattern<NormGradOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(NormGradOp op, PatternRewriter &rewriter) const override {
    RankedTensorType xType = op.getX().getType();
    if (!xType.hasStaticShape() || !op.getW().getType().hasStaticShape())
      return rewriter.notifyMatchFailure(op, "dynamic shapes are not supported");

    Location loc = op.getLoc();
    Type elemType = xType.getElementType();
    // Math type: f16 and bf16 are computed in f32, wider types in their own type.
    Type accType = elemType.getIntOrFloatBitWidth() < 32
                       ? Type(rewriter.getF32Type())
                       : elemType;
    // grad_w adds up one value per row. With many rows f32 is too imprecise.
    Type sumType = rewriter.getF64Type();
    ArrayRef<int64_t> shape = xType.getShape();
    unsigned rank = xType.getRank();

    // Indexing maps.
    AffineMap id = rewriter.getMultiDimIdentityMap(rank);
    AffineMap row = id.dropResult(rank - 1);
    AffineMap col = AffineMap::get(rank, 0, rewriter.getAffineDimExpr(rank - 1),
                                   rewriter.getContext());
    // Row sums reduce the last dimension, grad_w reduces all the others.
    SmallVector<utils::IteratorType> reduceLast(rank, utils::IteratorType::parallel);
    reduceLast.back() = utils::IteratorType::reduction;
    SmallVector<utils::IteratorType> reduceRows(rank, utils::IteratorType::reduction);
    reduceRows.back() = utils::IteratorType::parallel;

    auto constant = [&](Type type, double v) -> Value {
      return arith::ConstantOp::create(rewriter, loc,
                                       rewriter.getFloatAttr(type, v));
    };
    Value n = constant(accType, static_cast<double>(shape.back()));
    Value eps = constant(accType, op.getEpsAttr().getValueAsDouble());

    // A tensor of zeros to start a sum from, tagged with rms.part.
    auto zeros = [&](ArrayRef<int64_t> dims, Type type, StringRef part) -> Value {
      Value empty = tensor::EmptyOp::create(rewriter, loc, dims, type);
      auto fill = linalg::FillOp::create(rewriter, loc, constant(type, 0.0), empty);
      fill->setAttr("rms.part", rewriter.getStringAttr(part));
      return fill.getResult(0);
    };

    // Part 1, "sumsq": sum of x * x per row.
    Value ss0 = zeros(shape.drop_back(), accType, "sumsq_fill");
    auto sumsq = linalg::GenericOp::create(
        rewriter, loc, TypeRange{ss0.getType()}, ValueRange{op.getX()},
        ValueRange{ss0}, ArrayRef<AffineMap>{id, row}, reduceLast,
        [&](OpBuilder &b, Location l, ValueRange args) {
          // args = (x element, running sum)
          Value xv = convertFloat(b, l, args[0], accType);

          // sum += x * x
          Value sq = arith::MulFOp::create(b, l, xv, xv);
          Value s = arith::AddFOp::create(b, l, args[1], sq);
          linalg::YieldOp::create(b, l, s);
        });
    sumsq->setAttr("rms.part", rewriter.getStringAttr("sumsq"));

    // Part 2, "dot": sum of g * w * x per row.
    Value dot0 = zeros(shape.drop_back(), accType, "dot_fill");
    auto dot = linalg::GenericOp::create(
        rewriter, loc, TypeRange{dot0.getType()},
        ValueRange{op.getG(), op.getX(), op.getW()}, ValueRange{dot0},
        ArrayRef<AffineMap>{id, id, col, row}, reduceLast,
        [&](OpBuilder &b, Location l, ValueRange args) {
          // args = (g element, x element, w element, running sum)
          Value gv = convertFloat(b, l, args[0], accType);
          Value xv = convertFloat(b, l, args[1], accType);
          Value wv = convertFloat(b, l, args[2], accType);

          // sum += g * w * x
          Value gw = arith::MulFOp::create(b, l, gv, wv);
          Value gwx = arith::MulFOp::create(b, l, gw, xv);
          Value s = arith::AddFOp::create(b, l, args[3], gwx);
          linalg::YieldOp::create(b, l, s);
        });
    dot->setAttr("rms.part", rewriter.getStringAttr("dot"));

    // Part 3, "grads": grad_x (elementwise) and the sum for grad_w (over the
    // rows) in one op, so both are computed in one pass over x and g.
    Value gx0 = tensor::EmptyOp::create(rewriter, loc, shape, elemType);
    Value gw0 = zeros(shape.take_back(), sumType, "grad_w_fill");
    auto grads = linalg::GenericOp::create(
        rewriter, loc, TypeRange{xType, gw0.getType()},
        ValueRange{op.getG(), op.getX(), op.getW(), sumsq.getResult(0),
                   dot.getResult(0)},
        ValueRange{gx0, gw0},
        ArrayRef<AffineMap>{id, id, col, row, row, id, col}, reduceRows,
        [&](OpBuilder &b, Location l, ValueRange args) {
          // args = (g element, x element, w element, row sum of squares,
          //         row dot, grad_x element, running sum of grad_w)
          Value gv = convertFloat(b, l, args[0], accType);
          Value xv = convertFloat(b, l, args[1], accType);
          Value wv = convertFloat(b, l, args[2], accType);

          // r = rsqrt(ss / n + eps)
          Value mean = arith::DivFOp::create(b, l, args[3], n);
          Value v = arith::AddFOp::create(b, l, mean, eps);
          Value r = math::RsqrtOp::create(b, l, v);

          // c = dot * r^3 / n, the same for the whole row
          Value r2 = arith::MulFOp::create(b, l, r, r);
          Value r3 = arith::MulFOp::create(b, l, r2, r);
          Value dr3 = arith::MulFOp::create(b, l, args[4], r3);
          Value c = arith::DivFOp::create(b, l, dr3, n);

          // grad_x = r * g * w - x * c
          Value rg = arith::MulFOp::create(b, l, r, gv);
          Value rgw = arith::MulFOp::create(b, l, rg, wv);
          Value xc = arith::MulFOp::create(b, l, xv, c);
          Value gx = arith::SubFOp::create(b, l, rgw, xc);

          // grad_w += r * g * x
          Value rgx = arith::MulFOp::create(b, l, rg, xv);
          Value gw = arith::AddFOp::create(b, l, args[6],
                                           convertFloat(b, l, rgx, sumType));
          linalg::YieldOp::create(
              b, l, ValueRange{convertFloat(b, l, gx, elemType), gw});
        });
    grads->setAttr("rms.part", rewriter.getStringAttr("grads"));

    // Part 4, "round": grad_w back to the element type.
    Value gradW = grads.getResult(1);
    if (elemType != sumType) {
      Value e = tensor::EmptyOp::create(rewriter, loc, shape.take_back(), elemType);
      AffineMap id1 = rewriter.getMultiDimIdentityMap(1);
      auto round = linalg::GenericOp::create(
          rewriter, loc, TypeRange{e.getType()}, ValueRange{gradW},
          ValueRange{e}, ArrayRef<AffineMap>{id1, id1},
          ArrayRef<utils::IteratorType>{utils::IteratorType::parallel},
          [&](OpBuilder &b, Location l, ValueRange args) {
            // args = (sum, output element)
            linalg::YieldOp::create(b, l, convertFloat(b, l, args[0], elemType));
          });
      round->setAttr("rms.part", rewriter.getStringAttr("round"));
      gradW = round.getResult(0);
    }

    rewriter.replaceOp(op, {grads.getResult(0), gradW});
    return success();
  }
};

struct RmsToLinalg : rms::impl::RmsToLinalgBase<RmsToLinalg> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<NormOpLowering, NormGradOpLowering>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace