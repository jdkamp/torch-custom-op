module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    // 1. Find the operations that rms-opt --rms-to-linalg created.
    %sumsq = transform.structured.match ops{["linalg.generic"]}
        attributes {rms.part = "sumsq"} in %root
        : (!transform.any_op) -> !transform.any_op
    %normalize = transform.structured.match ops{["linalg.generic"]}
        attributes {rms.part = "normalize"} in %root
        : (!transform.any_op) -> !transform.any_op
    %fill = transform.structured.match ops{["linalg.fill"]} in %root
        : (!transform.any_op) -> !transform.any_op

    // 2. Tile normalize into rows: one loop iteration per row.
    %tiled, %loop = transform.structured.tile_using_forall %normalize tile_sizes [1]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op)

    // 3. Pull the producers into that loop: first sumsq, then the fill it needs.
    %sumsq_fused, %loop2 = transform.structured.fuse_into_containing_op %sumsq into %loop
        : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
    %fill_fused, %loop3 = transform.structured.fuse_into_containing_op %fill into %loop2
        : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)

    // 4. Split the row sum into 32 interleaved partial sums: the loop walks
    //    the row in steps of 32 and adds element k of each step to partial
    //    sum k. The order of the additions is now explicit in the IR.
    %fill_p, %partial, %combine, %rloop = transform.structured.tile_reduction_using_for %sumsq_fused
        by tile_sizes = [0, 32]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op)

    // 5. Turn the 32-wide step and the final combine into vector ops.
    transform.structured.vectorize %partial : !transform.any_op
    transform.structured.vectorize %combine : !transform.any_op
    
    transform.yield
  }
}