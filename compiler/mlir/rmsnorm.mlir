#id  = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d0)>
#col = affine_map<(d0, d1) -> (d1)>

func.func @rmsnorm(%x: tensor<8192x4096xf32>, %w: tensor<4096xf32>) -> tensor<8192x4096xf32> attributes {llvm.emit_c_interface} {
  %zero = arith.constant 0.0 : f32
  %n    = arith.constant 4096.0 : f32
  %eps  = arith.constant 1.0e-6 : f32

  // Part 1, "sumsq" in fuse.mlir: sum of squares per row (a reduction).
  %e0  = tensor.empty() : tensor<8192xf32>
  %acc = linalg.fill ins(%zero : f32) outs(%e0 : tensor<8192xf32>) -> tensor<8192xf32>
  %ss = linalg.generic {indexing_maps = [#id, #row],
                        iterator_types = ["parallel", "reduction"],
                        rms.part = "sumsq"}
      ins(%x : tensor<8192x4096xf32>) outs(%acc : tensor<8192xf32>) {
  ^bb0(%xv: f32, %a: f32):
    %sq = arith.mulf %xv, %xv : f32
    %s  = arith.addf %a, %sq : f32
    linalg.yield %s : f32
  } -> tensor<8192xf32>

  // Part 2, "normalize" in fuse.mlir: y = w * x * rsqrt(ss / n + eps) (elementwise).
  %e1 = tensor.empty() : tensor<8192x4096xf32>
  %y = linalg.generic {indexing_maps = [#id, #row, #col, #id],
                       iterator_types = ["parallel", "parallel"],
                       rms.part = "normalize"}
      ins(%x, %ss, %w : tensor<8192x4096xf32>, tensor<8192xf32>, tensor<4096xf32>)
      outs(%e1 : tensor<8192x4096xf32>) {
  ^bb0(%xv: f32, %s: f32, %wv: f32, %out: f32):
    %mean = arith.divf %s, %n : f32
    %v    = arith.addf %mean, %eps : f32
    %inv  = math.rsqrt %v : f32
    %xh   = arith.mulf %xv, %inv : f32
    %r    = arith.mulf %xh, %wv : f32
    linalg.yield %r : f32
  } -> tensor<8192x4096xf32>

  return %y : tensor<8192x4096xf32>
}
