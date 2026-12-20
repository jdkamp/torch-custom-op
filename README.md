# torch-custom-op

[![tests](https://github.com/jdkamp/torch-custom-op/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/jdkamp/torch-custom-op/actions/workflows/tests.yml)
[![cuda-build](https://github.com/jdkamp/torch-custom-op/actions/workflows/cuda-build.yml/badge.svg?branch=main)](https://github.com/jdkamp/torch-custom-op/actions/workflows/cuda-build.yml)

Fused RMSNorm as a PyTorch custom operator: CPU and CUDA kernels registered with the dispatcher, a backward that is its own dispatcher op, fake kernels for tracing, and full `torch.compile` support with no graph breaks.

The operator is deliberately chosen to be simple. The goal of this project is integrating a custom op into PyTorch correctly, so that autograd, `opcheck` and `torch.compile` work with it.

## Install and usage

```bash
pip install torch
pip install -e . --no-build-isolation
```

```python
import torch, rmsnorm

device = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.randn(4, 512, device=device)
weight = torch.ones(512, device=device)
y = torch.ops.rmsnorm.rmsnorm(x, weight, 1e-6)
```

## Integration

- `rmsnorm` and `rmsnorm_backward` are dispatcher ops with CPU and CUDA kernels.
- The CUDA kernels size the block to the row: each thread handles 8 elements, so a row of `n` elements gets `ceil(n / 8)` threads, rounded up to a multiple of 32 and capped at 1024. Row sums are reduced with warp shuffles, then across warps with shared memory.
- The kernels fall back to 256 threads per row, reading the row from memory in each pass, if the row is longer than 8192 elements, the block is too large for the kernel's register usage, `n` is not a multiple of the vector width (16 bytes), or a tensor is not 16-byte aligned.
- Autograd is registered with `register_autograd`. The backward is its own dispatcher op, so `torch.compile` can trace it.
- Both ops have fake kernels. `opcheck` passes for both.
- Supported dtypes are float32, float64, float16 and bfloat16. For float16 and bfloat16 the kernels load and store in the input dtype but compute in float32.

## Benchmark

NVIDIA T4, input (8192, 4096), median of `torch.utils.benchmark.Timer`.
Reproduce with `python bench/bench.py`. `x.clone()` reads and writes the input once, so it is the reference for the forward.

**float32**

| | Forward | Forward + backward |
|---|---|---|
| `x.clone()` (reference)   | 1.15 ms     | |
| Naive eager PyTorch       | 3.90 ms     | 16.75 ms |
| `F.rms_norm`              | 1.64 ms     | 5.42 ms |
| `torch.compile` (naive)   | 1.14 ms     | 2.87 ms |
| **This op**               | **1.14 ms** | **2.81 ms** |

**float16**

| | Forward | Forward + backward |
|---|---|---|
| `x.clone()` (reference)   | 0.57 ms     | |
| Naive eager PyTorch       | 2.22 ms     | 8.73 ms |
| `F.rms_norm`              | 0.75 ms     | 2.70 ms |
| `torch.compile` (naive)   | 0.55 ms     | 1.45 ms |
| **This op**               | **0.55 ms** | **1.37 ms** |

The runtime was improved by the following measures:

- Register caching: each thread keeps its slice of the row in registers, so every input is read from memory only once.
- Two-stage reduction for `grad_weight`: the backward launches as many blocks as fit on the GPU at once. Each block sums many rows in registers and writes one row of partial sums, which are then summed into the final gradient.
- Vectorized memory access: each thread loads and stores 16 bytes at a time instead of one element. This made float16 faster and left the float32 forward unchanged, since it was already at the bandwidth limit.

### Bandwidth sweep

Same total size (8192 × 4096 elements), different row lengths `n`, NVIDIA T4.
Reproduce with `python bench/sweep.py`. Bandwidth counts the bytes the op must move:
the forward reads `x` and writes `y`, the backward reads `g` and `x` and writes `grad_x`.
The T4's peak bandwidth is 320 GB/s.

**float32**

| `n` | Forward | Backward | Forward + backward | `torch.compile` F+B |
|---|---|---|---|---|
| 512   | 233 GB/s | 238 GB/s | 2.84 ms | 2.87 ms |
| 1024  | 233 GB/s | 240 GB/s | 2.83 ms | 2.86 ms |
| 2048  | 234 GB/s | 241 GB/s | 2.81 ms | 2.84 ms |
| 4096  | 236 GB/s | 242 GB/s | 2.80 ms | 2.86 ms |
| 8192  | 241 GB/s | 243 GB/s | 2.77 ms | 4.55 ms |
| 16384 | 151 GB/s |  89 GB/s | 6.29 ms | 4.39 ms |

**float16**

| `n` | Forward | Backward | Forward + backward | `torch.compile` F+B |
|---|---|---|---|---|
| 512   | 243 GB/s | 220 GB/s | 1.42 ms | 1.44 ms |
| 1024  | 242 GB/s | 227 GB/s | 1.40 ms | 1.44 ms |
| 2048  | 243 GB/s | 234 GB/s | 1.39 ms | 1.41 ms |
| 4096  | 249 GB/s | 239 GB/s | 1.37 ms | 1.44 ms |
| 8192  | 249 GB/s | 236 GB/s | 1.38 ms | 2.02 ms |
| 16384 | 111 GB/s |  62 GB/s | 4.44 ms | 2.03 ms |

- Up to `n = 8192`, forward and backward reach about 75% of peak bandwidth, the same as `x.clone()`.
- At `n = 8192`, `torch.compile` slows down in forward + backward, and the op is about 1.5× faster.
- At `n = 16384`, the fallback kernels run and `torch.compile` is 1.4× (float32) to 2.2× (float16) faster. The numbers match the extra memory traffic: the fallback forward reads `x` twice (3 instead of 2 passes, 64% of `x.clone()`), and the fallback backward writes and then re-reads a `grad_weight` buffer as large as the input (about 8 instead of 3 passes, 37% of the cached kernel's bandwidth in float32).

## Tests

```bash
pip install pytest
python -m pytest tests
```

`tests/test_cuda.py` is skipped without a CUDA environment.

## RMSNorm in MLIR

The same forward and backward pass as ops in a small custom MLIR dialect (`rms.norm`, `rms.norm_grad`), lowered through `linalg` to CPU code with MLIR/LLVM, with and without row fusion via the transform dialect, and callable from PyTorch as `torch.ops.mlir.rmsnorm`. See [compiler/mlir/README.md](compiler/mlir/README.md).
