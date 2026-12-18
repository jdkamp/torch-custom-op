// Like fuse.mlir, but for the ops that rms-opt --rms-to-linalg creates from
// rms.norm_grad.
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    // 1. Find the operations by their rms.part tags.
    %sumsq = transform.structured.match ops{["linalg.generic"]}
        attributes {rms.part = "sumsq"} in %root
        : (!transform.any_op) -> !transform.any_op
    %sumsq_fill = transform.structured.match ops{["linalg.fill"]}
        attributes {rms.part = "sumsq_fill"} in %root
        : (!transform.any_op) -> !transform.any_op
    %dot = transform.structured.match ops{["linalg.generic"]}
        attributes {rms.part = "dot"} in %root
        : (!transform.any_op) -> !transform.any_op
    %dot_fill = transform.structured.match ops{["linalg.fill"]}
        attributes {rms.part = "dot_fill"} in %root
        : (!transform.any_op) -> !transform.any_op
    %grads = transform.structured.match ops{["linalg.generic"]}
        attributes {rms.part = "grads"} in %root
        : (!transform.any_op) -> !transform.any_op

    // 2. Tile grads into rows: one loop iteration per row. This is a sequential
    //    scf.for and not a forall, because every row adds to the same grad_w.
    %tiled, %loop = transform.structured.tile_using_for %grads tile_sizes [1]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op)

    // 3. Pull the two row sums and the fills they need into that loop.
    %dot_fused, %loop2 = transform.structured.fuse_into_containing_op %dot into %loop
        : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
    %dot_fill_fused, %loop3 = transform.structured.fuse_into_containing_op %dot_fill into %loop2
        : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
    %sumsq_fused, %loop4 = transform.structured.fuse_into_containing_op %sumsq into %loop3
        : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
    %sumsq_fill_fused, %loop5 = transform.structured.fuse_into_containing_op %sumsq_fill into %loop4
        : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)

    // 4. Split both row sums into 32 interleaved partial sums, as in fuse.mlir.
    %fill_s, %partial_s, %combine_s, %rloop_s = transform.structured.tile_reduction_using_for %sumsq_fused
        by tile_sizes = [0, 32]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op)
    %fill_d, %partial_d, %combine_d, %rloop_d = transform.structured.tile_reduction_using_for %dot_fused
        by tile_sizes = [0, 32]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op)

    // 5. Turn the 32-wide steps and the final combines into vector ops.
    transform.structured.vectorize %partial_s : !transform.any_op
    transform.structured.vectorize %combine_s : !transform.any_op
    transform.structured.vectorize %partial_d : !transform.any_op
    transform.structured.vectorize %combine_d : !transform.any_op

    transform.yield
  }
}
