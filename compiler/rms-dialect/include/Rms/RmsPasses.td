#ifndef RMS_PASSES
#define RMS_PASSES

include "mlir/Pass/PassBase.td"

def RmsToLinalg : Pass<"rms-to-linalg"> {
  let summary = "Lower rms.norm and rms.norm_grad to linalg.generic ops";
  let description = [{
    Replaces every rms.norm with a per-row sum of squares (a reduction over the
    last dimension) and an elementwise normalize. The two ops carry the tags
    rms.part = "sumsq" and rms.part = "normalize", so transform scripts can
    find them.

    Every rms.norm_grad becomes two per-row sums ("sumsq" and "dot"), one op
    that computes both gradients ("grads") and, except for f64, the rounding of
    grad_w ("round"), which is summed in f64.

    Only static shapes are supported.
  }];
  // Dialects whose ops the pass creates; MLIR loads them before the pass runs.
  let dependentDialects = [
    "::mlir::arith::ArithDialect",
    "::mlir::linalg::LinalgDialect",
    "::mlir::math::MathDialect",
    "::mlir::tensor::TensorDialect",
  ];
}

#endif // RMS_PASSES
