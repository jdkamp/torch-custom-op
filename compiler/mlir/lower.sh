#!/bin/bash
# Lower an RMSNorm stage by stage and keep every intermediate result.
#   ./lower.sh [--fuse] input.mlir
#   --fuse       apply fuse.mlir first (tile rows + fuse), results in out/fused/
#                instead of out/
#   input.mlir   either the two tagged linalg.generic ops (rmsnorm.mlir), or
#                rms.norm from ../rms-dialect (lowered first with rms-opt)
set -e

fuse=0
input=
for arg in "$@"; do
    case "$arg" in
        --fuse) fuse=1 ;;
        # Make the path absolute, because the script changes directory below.
        *) input="$(cd "$(dirname "$arg")" && pwd)/$(basename "$arg")" ;;
    esac
done
if [[ -z $input ]]; then
    echo "usage: $0 [--fuse] input.mlir" >&2
    exit 1
fi
cd "$(dirname "$0")"

dir=out
if [[ $fuse == 1 ]]; then
    dir=out/fused
fi
mkdir -p "$dir"

# Our own dialect: rms.norm becomes the two tagged linalg.generic ops (see
# ../rms-dialect). Skipped if the input is already in linalg, like rmsnorm.mlir.
RMS_OPT=${RMS_OPT:-../rms-dialect/build/rms-opt/rms-opt}
if grep -q "rms\.norm" "$input"; then
    "$RMS_OPT" "$input" --rms-to-linalg -o "$dir/00_linalg.mlir"
    input="$dir/00_linalg.mlir"
fi

if [[ $fuse == 1 ]]; then
    # Tile into rows and pull sumsq into the row loop (see fuse.mlir).
    mlir-opt "$input" \
        --transform-preload-library="transform-library-paths=fuse.mlir" \
        --transform-interpreter --canonicalize -o "$dir/00_fused.mlir"
    input="$dir/00_fused.mlir"
fi

# Tensors become buffers (memref). Function arguments become plain contiguous
# row-major arrays (identity layout), so element (i, j) sits at i * N + j and
# the caller must pass contiguous data. Small buffers,
# like the per-row sum, go on the stack (alloca) instead of the heap (malloc),
# so LLVM can later keep them in registers.
mlir-opt "$input" \
    --one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map" \
    --promote-buffers-to-stack -o "$dir/01_bufferized.mlir"

# linalg.generic and scf.forall become nested scf.for loops. The combine of the
# partial sums (vector.multi_reduction) becomes a horizontal add over one vector.
mlir-opt "$dir/01_bufferized.mlir" \
    --scf-forall-to-for --convert-linalg-to-loops \
    --lower-vector-multi-reduction=lowering-strategy=inner-reduction \
    --canonicalize -o "$dir/02_loops.mlir"

# Vector transfers that need it get loops; structured loops become branches
# between blocks.
mlir-opt "$dir/02_loops.mlir" \
    --convert-vector-to-scf --convert-scf-to-cf -o "$dir/03_cf.mlir"

# Every remaining dialect becomes the LLVM dialect.
mlir-opt "$dir/03_cf.mlir" \
    --convert-vector-to-llvm --convert-math-to-llvm --expand-strided-metadata --lower-affine \
    --convert-arith-to-llvm --finalize-memref-to-llvm --convert-func-to-llvm \
    --convert-cf-to-llvm --reconcile-unrealized-casts -o "$dir/04_llvm.mlir"

# Leave MLIR: real LLVM IR.
mlir-translate --mlir-to-llvmir "$dir/04_llvm.mlir" -o "$dir/05_rmsnorm.ll"

# LLVM's own optimizations (mem2reg, loop-invariant code motion, unrolling, ...).
# The module has no target, so tell opt which CPU it optimizes for; without it
# the vectorizer assumes there are no SIMD registers.
OPT=${OPT:-/opt/homebrew/opt/llvm/bin/opt}
CLANG=${CLANG:-/opt/homebrew/opt/llvm/bin/clang}
"$OPT" -S -O2 -mtriple="$("$CLANG" -print-target-triple)" \
    "$dir/05_rmsnorm.ll" -o "$dir/06_rmsnorm_O2.ll"

# Machine code: a shared library that check.py calls through
# _mlir_ciface_rmsnorm (needs llvm.emit_c_interface on the function).
"$CLANG" -shared -O2 -Wno-override-module "$dir/05_rmsnorm.ll" -o "$dir/librmsnorm.dylib"

wc -l "$dir"/*.*
