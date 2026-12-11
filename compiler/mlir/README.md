# RMSNorm in MLIR

The same RMSNorm forward as the custom op, but written as MLIR and compiled to CPU machine code by the MLIR/LLVM toolchain. The goal is to see each lowering step and to compare what the compiler does with the hand-written kernels in `csrc/`.

## Files

| File | Purpose |
|---|---|
| `rmsnorm.mlir` | RMSNorm as two `linalg.generic` ops: a per-row sum of squares (reduction) and an elementwise normalize. |
| `fuse.mlir` | Transform dialect script: tiles `normalize` into one row per iteration, pulls `sumsq` (and its `linalg.fill`) into that loop, splits the row sum into 32 partial sums and vectorizes them. Finds the ops by their `rms.part` tag. |
| `lower.sh` | Lowers an input file stage by stage and keeps every intermediate file in `out/` (or `out/fused/` with `--fuse`). The input is either `rmsnorm.mlir` or a file with `rms.norm` from `../rms-dialect`, which is first lowered with `rms-opt`. |
| `check.py` | Loads the shared library with ctypes, calls `_mlir_ciface_rmsnorm` and compares the result with `torch.ops.rmsnorm.rmsnorm`. |
| `bench_cpu.py` | Single-thread CPU benchmark of both MLIR variants against `x.clone()`, the custom op and `F.rms_norm`. |

## Usage

Needs `mlir-opt` and `mlir-translate` on `PATH`, plus LLVM's `opt` and `clang`. Run the Python scripts from the project venv, with the `rmsnorm` package installed.

```bash
./lower.sh rmsnorm.mlir                     # plain lowering, out/
./lower.sh --fuse rmsnorm.mlir              # tiled and fused, out/fused/
./lower.sh --fuse ../rms-dialect/test/norm.mlir   # from rms.norm
python check.py out/librmsnorm.dylib
python check.py out/fused/librmsnorm.dylib
python bench_cpu.py
```

## Custom dialect: rms.norm

`../rms-dialect` is a small MLIR dialect with one op, `rms.norm`, and a pass `--rms-to-linalg` that lowers it to the two tagged generics from `rmsnorm.mlir`. `lower.sh` runs this pass first when the input contains `rms.norm`.

```mlir
%y = rms.norm %x, %w {eps = 1.0e-6 : f32} : tensor<8192x4096xf32>, tensor<4096xf32> -> tensor<8192x4096xf32>
```

Build and test (needs `lit` from `pip install lit`):

```bash
cd ../rms-dialect
cmake -G Ninja -B build -DMLIR_DIR=$(brew --prefix llvm)/lib/cmake/mlir
ninja -C build
ninja -C build check-rms
```

Only static shapes for now.

## Lowering stages

| Output | Pass(es) | What changes |
|---|---|---|
| `00_fused.mlir` | `--transform-interpreter` with `fuse.mlir` (only with `--fuse`) | Both generics now sit inside one `scf.forall` over rows. Each iteration works on 1-row slices. The row sum is an `scf.for` in steps of 32 over `vector<1x32xf32>` partial sums, followed by one `vector.multi_reduction`. |
| `01_bufferized.mlir` | `--one-shot-bufferize`, `--promote-buffers-to-stack` | Tensors become memrefs (buffers). Small temporaries move from `malloc` to the stack. |
| `02_loops.mlir` | `--scf-forall-to-for`, `--convert-linalg-to-loops`, `--lower-vector-multi-reduction` | Every remaining `linalg.generic` becomes nested `scf.for` loops with explicit loads and stores. The combine of the partial sums becomes one horizontal `vector.reduction`. |
| `03_cf.mlir` | `--convert-vector-to-scf`, `--convert-scf-to-cf` | Structured loops become blocks and branches. |
| `04_llvm.mlir` | `--convert-*-to-llvm`, `--finalize-memref-to-llvm`, ... | Everything is in the LLVM dialect; memrefs are descriptor structs. |
| `05_rmsnorm.ll` | `mlir-translate --mlir-to-llvmir` | Real LLVM IR, outside MLIR. |
| `06_rmsnorm_O2.ll` | `opt -O2` with the host target triple | LLVM's own optimizations, including the loop vectorizer (`<4 x float>` NEON). |
| `librmsnorm.dylib` | `clang -shared -O2` | Machine code that `check.py` calls. |

## Results

One thread, shape `(8192, 4096)` float32, median of 10 runs:

| Variant | Time |
|---|---|
| `x.clone()` (memory ceiling: read once, write once) | 3.35 ms |
| MLIR fused            | 4.72 ms |
| `F.rms_norm`          | 12.55 ms |
| MLIR plain            | 34.72 ms |

## Findings

**The row sum is latency bound unless it is split.** In the plain version each add waits for the previous one, and LLVM may not reorder floating-point adds on its own. The fused version splits the sum into independent partial sums in the IR. They fill several SIMD registers, so the CPU can work on many adds at once instead of waiting for each result. The new order is explicit in the IR instead of a `fastmath<reassoc>` permission. How many partial sums are best depends on the CPU; it is the tile size in `fuse.mlir`.

**Fusion saves a pass over main memory.** Fused, each row is summed and normalized while it is still in cache, so `x` is read from main memory once instead of twice (inferred from the timing, not measured).

**The fused loop matches the CUDA fallback kernel.** The cached kernel goes further and keeps the row in registers.

**The compiler does not need to know that this is RMSNorm.** Fusion only uses the indexing maps, so the same script works for any "reduce per row, then elementwise" op, such as LayerNorm or softmax.
