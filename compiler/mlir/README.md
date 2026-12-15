# RMSNorm in MLIR

The same RMSNorm forward as the custom op, but written as MLIR and compiled to CPU machine code by the MLIR/LLVM toolchain. The goal is to see each lowering step and to compare what the compiler does with the hand-written kernels in `csrc/`.

## Files

| File | Purpose |
|---|---|
| `../rms-dialect/` | A small MLIR dialect with the op `rms.norm` and a pass that lowers it to two `linalg.generic` ops: a per-row sum of squares (reduction) and an elementwise normalize, tagged with `rms.part`. |
| `fuse.mlir` | Transform dialect script: tiles `normalize` into one row per iteration, pulls `sumsq` (and its `linalg.fill`) into that loop, splits the row sum into 32 partial sums and vectorizes them. Finds the ops by their `rms.part` tag. |
| `lower.sh` | Lowers a file with `rms.norm` stage by stage and keeps every intermediate file in `out/` (or `out/fused/` with `--fuse`, or any folder with `--out`). |
| `torch_op.py` | `torch.ops.mlir.rmsnorm`: fills shape, dtype and eps into an `rms.norm` template, compiles it once with `lower.sh`, caches the library in `out/cache/` and calls it through ctypes. |
| `check.py` | Calls a library from a manual `lower.sh` run and compares the result with `torch.ops.rmsnorm.rmsnorm`. |

## Usage

Needs `mlir-opt` and `mlir-translate` on `PATH`, plus LLVM's `opt` and `clang`, and the dialect built (see below). Run the Python scripts from the project venv, with the `rmsnorm` package installed.

```bash
./lower.sh ../rms-dialect/test/norm.mlir           # plain lowering, out/
./lower.sh --fuse ../rms-dialect/test/norm.mlir    # tiled and fused, out/fused/
python check.py out/fused/librmsnorm.dylib
```

From PyTorch, every new shape and dtype is compiled on the first call:

```python
import torch_op
y = torch.ops.mlir.rmsnorm(x, w, 1e-6)
```

The forward tests in `tests/test_cpu.py` run on both the C++ op and this op, and `bench/bench.py` measures it on the CPU.

## Custom dialect: rms.norm

`../rms-dialect` is a small MLIR dialect with one op, `rms.norm`, and a pass `--rms-to-linalg`. `lower.sh` runs this pass first.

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
| `00_linalg.mlir` | `rms-opt --rms-to-linalg` | `rms.norm` becomes the two tagged generics. f16 and bf16 are computed in f32. |
| `00_fused.mlir` | `--transform-interpreter` with `fuse.mlir` (only with `--fuse`) | Both generics now sit inside one `scf.forall` over rows. Each iteration works on 1-row slices. The row sum is an `scf.for` in steps of 32 over `vector<1x32xf32>` partial sums, followed by one `vector.multi_reduction`. |
| `01_bufferized.mlir` | `--eliminate-empty-tensors`, `--one-shot-bufferize`, `--promote-buffers-to-stack` | Tensors become memrefs (buffers). A result that goes into a destination argument is written there directly. Small temporaries move from `malloc` to the stack. |
| `02_loops.mlir` | `--scf-forall-to-for`, `--convert-linalg-to-loops`, `--lower-vector-multi-reduction` | Every remaining `linalg.generic` becomes nested `scf.for` loops with explicit loads and stores. The combine of the partial sums becomes one horizontal `vector.reduction`. |
| `03_cf.mlir` | `--convert-vector-to-scf`, `--convert-scf-to-cf` | Structured loops become blocks and branches. |
| `04_llvm.mlir` | `--convert-*-to-llvm`, `--finalize-memref-to-llvm`, ... | Everything is in the LLVM dialect; memrefs are descriptor structs. |
| `05_rmsnorm.ll` | `mlir-translate --mlir-to-llvmir` | Real LLVM IR, outside MLIR. |
| `06_rmsnorm_O2.ll` | `opt -O2` with the host target triple | LLVM's own optimizations, including the loop vectorizer (SIMD width depends on the target, e.g. `<4 x float>` on ARM NEON). |
| `librmsnorm.dylib` | `clang -shared -O2` | Machine code that `torch_op.py` or `check.py` calls. |

## Results

Forward on the CPU with `bench/bench.py`, shape `(8192, 4096)` float32. The MLIR code runs on one thread.

| Variant | Time |
|---|---|
| `x.clone()` (memory ceiling: read once, write once) | 3.26 ms |
| `torch.ops.mlir.rmsnorm` (fused) | 4.46 ms |
| `F.rms_norm`          | 12.29 ms |
| MLIR, not fused       | 34.01 ms |

## Findings

**The row sum is latency bound unless it is split.** In the plain version each add waits for the previous one, and LLVM may not reorder floating-point adds on its own. The fused version splits the sum into independent partial sums in the IR. They fill several SIMD registers, so the CPU can work on many adds at once instead of waiting for each result. The new order is explicit in the IR instead of a `fastmath<reassoc>` permission. How many partial sums are best depends on the CPU; it is the tile size in `fuse.mlir`.

**Fusion saves a pass over main memory.** Fused, each row is summed and normalized while it is still in cache, so `x` is read from main memory once instead of twice (inferred from the timing, not measured).

**The fused loop matches the CUDA fallback kernel.** The cached kernel goes further and keeps the row in registers.

**The compiler does not need to know that this is RMSNorm.** Fusion only uses the indexing maps, so the same script works for any "reduce per row, then elementwise" op, such as LayerNorm or softmax.
