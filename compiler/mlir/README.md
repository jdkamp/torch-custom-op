# RMSNorm in MLIR

The same RMSNorm forward and backward as the custom op, but written as MLIR and compiled to CPU machine code by the MLIR/LLVM toolchain. The goal is to learn how MLIR lowers an op to machine code, and to see if the result can keep up with the C++ kernel in `csrc/`.

## How it works

The op is written as `rms.norm` (or `rms.norm_grad` for the backward) in a small custom dialect, `../rms-dialect`. A pass lowers it to a few `linalg.generic` ops, such as a sum of squares per row and an elementwise normalize.

With `--fuse`, a transform dialect script (`fuse.mlir` or `fuse_grad.mlir`) turns these ops into one loop over the rows and splits each row sum into 32 partial sums that can be vectorized. The backward loop is sequential, because every row adds to the same `grad_w`.

`lower.sh` runs the whole pipeline down to a shared library and keeps every intermediate file. `torch_op.py` calls it for each new shape, dtype and eps, caches the result in `out/cache/` and makes it available as `torch.ops.mlir.rmsnorm` and `torch.ops.mlir.rmsnorm_backward`.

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

`tests/test_cpu.py` runs the same tests on the C++ and the MLIR ops, and `bench/bench.py` compares their speed.

## Custom dialect: rms.norm

`../rms-dialect` is a small MLIR dialect with two ops, `rms.norm` and `rms.norm_grad`, and a pass `--rms-to-linalg`. `lower.sh` runs this pass first.

```mlir
%y = rms.norm %x, %w {eps = 1.0e-6 : f32} : tensor<8192x4096xf32>, tensor<4096xf32> -> tensor<8192x4096xf32>
```

`rms.norm_grad` returns both gradients. It is lowered to two row sums (`sumsq`, `dot`), one op that computes both gradients (`grads`) and a final rounding of `grad_w` (`round`), which is summed in f64.

Build and test (needs `lit` from `pip install lit`). Replace `<path-to-llvm>` with your LLVM installation:

```bash
cd ../rms-dialect
cmake -G Ninja -B build -DMLIR_DIR=<path-to-llvm>/lib/cmake/mlir
ninja -C build
ninja -C build check-rms
```

Only static shapes for now.

## Lowering stages

`lower.sh` writes one file per stage, so you can see what each step changes:

```
rms.norm
  -> linalg.generic      00_linalg.mlir, 00_fused.mlir with --fuse
  -> memrefs             01_bufferized.mlir
  -> loops               02_loops.mlir
  -> branches            03_cf.mlir
  -> LLVM dialect        04_llvm.mlir
  -> LLVM IR             05_rmsnorm.ll, 06_rmsnorm_O2.ll after opt -O2
  -> shared library      librmsnorm.dylib
```


## Results

On the CPU with `bench/bench.py`, shape `(8192, 4096)` float32. The C++ op and the MLIR code run on one thread.

| Variant | Forward | Forward + backward |
|---|---|---|
| `x.clone()` (memory ceiling: read once, write once) | 3.24 ms | |
| `torch.ops.rmsnorm.rmsnorm` (hand-written C++) | 4.34 ms | 18.37 ms |
| `torch.ops.mlir.rmsnorm` (fused) | 4.49 ms | 19.25 ms |
| `F.rms_norm` | 12.24 ms | 81.78 ms |
| MLIR, not fused | 33.77 ms | |

## Findings

The first C++ kernel took 38 ms for the forward, about as long as the unfused MLIR version. Both add up each row one element at a time, and the compiler may not reorder floating-point adds to vectorize that. Splitting the sum into 32 partial sums fixed it in both. The C++ math also changed from f64 to f32, like in the MLIR version, and now they are equally fast (4.3 and 4.5 ms).
