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

def Rms_NormGradOp: Rms_Op<"norm_grad", [Pure]> {
  let summary = "Gradient of rms.norm with respect to x and w.";
  let description = [{
    `g`is the gradient of the loss with respect to the output of `rms.norm`.
    With  `r = rsqrt(mean(x^2, last_dim) + eps)` and n elements per row.
    
    dot    =  sum(g * w * x, dim last_dim)
    grad_x = r * g * w - x * dot * r^3 / n
    grad_w = sum(g * x * r, all dimensions except last)
  }];

  let arguments = (ins RankedTensorOf<[AnyFloat]>:$g,
                       RankedTensorOf<[AnyFloat]>:$x,
                       RankedTensorOf<[AnyFloat]>:$w,
                       F32Attr:$eps);
  let results = (outs RankedTensorOf<[AnyFloat]>:$grad_x, 
                      RankedTensorOf<[AnyFloat]>:$grad_w);
  
  let hasVerifier = 1;

  // %gx, %gw = rms.norm_grad %g, %x, %w {eps = 1.0e-6 : f32}
  //     : tensor<..>, tensor<..>, tensor<..> -> tensor<..>, tensor<..>
  let assemblyFormat = [{
    $g `,` $x `,` $w attr-dict `:` type($g) `,` type($x) `,` type($w)
    `->` type($grad_x) `,` type($grad_w)
  }];
}

#endif // RMS_OPS