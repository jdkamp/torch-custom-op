#ifndef RMS_OPS
#define RMS_OPS

include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Rms_Dialect : Dialect {
  let name = "rms";
  let summary = "Normalization ops, lowered to linalg";
  let cppNamespace = "::mlir::rms";
}

// Base class for all ops of the dialect: sets the dialect and the "rms." prefix.
class Rms_Op<string mnemonic, list<Trait> traits = []>
    : Op<Rms_Dialect, mnemonic, traits>;

def Rms_NormOp: Rms_Op<"norm", [Pure]> {
    let summary = "RMS normalization over the last dimension";
    let description = [{
        Computes `y = x * rsqrt(mean(x^2, last_dim) + eps) * w`.
        `w` has one element per column of `x`, `y` has the shape of `x`.
    }];

    let arguments = (ins RankedTensorOf<[AnyFloat]>:$x,
                         RankedTensorOf<[AnyFloat]>:$w,
                         F32Attr:$eps);
    let results = (outs RankedTensorOf<[AnyFloat]>:$y);

    // Shape checks that the type constraints above cannot express: see
    // NormOp::verify() in RmsDialect.cpp.
    let hasVerifier = 1;

    // %y = rms.norm %x, %w {eps = 1.0e-6 : f32} : tensor<..>, tensor<..> -> tensor<..>
    let assemblyFormat = [{
        $x `,` $w attr-dict `:` type($x) `,` type($w) `->` type($y)
    }];
}

#endif // RMS_OPS