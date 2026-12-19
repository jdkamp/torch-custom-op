"""Forward and backward benchmark for the rmsnorm custom op."""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import torch.utils.benchmark as benchmark

import rmsnorm  # noqa: F401

# The same ops compiled with MLIR (compiler/mlir/torch_op.py), CPU only.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compiler" / "mlir"))
try:
    import torch_op
    HAS_MLIR = True
except ImportError:
    HAS_MLIR = False

EPS = 1e-6


def naive(x, w):
    return w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)


def measure(fn):
    fn()  # warm-up for the torch.compile variant this also triggers compilation
    timer = benchmark.Timer(stmt="fn()", globals={"fn": fn})
    return timer.blocked_autorange(min_run_time=1.0).median


def bench_forward(device, rows, n, dtype):
    x = torch.randn(rows, n, device=device, dtype=dtype)
    w = torch.randn(n, device=device, dtype=dtype)
    compiled_naive = torch.compile(naive)

    variants = {
        "x.clone() (ceiling)": lambda: x.clone(),
        "custom op": lambda: torch.ops.rmsnorm.rmsnorm(x, w, EPS),
        "naive eager": lambda: naive(x, w),
        "F.rms_norm": lambda: F.rms_norm(x, (n,), w, EPS),
        "torch.compile(naive)": lambda: compiled_naive(x, w),
    }
    # The warm-up call in measure() compiles the MLIR op. "not fused" skips
    # fuse.mlir and shows what tiling, fusion and partial sums bring.
    if device == "cpu" and HAS_MLIR:
        variants["mlir op"] = lambda: torch.ops.mlir.rmsnorm(x, w, EPS)
        variants["mlir op, not fused"] = lambda: torch_op.run(x, w, EPS, fuse=False)

    print("forward")
    for label, fn in variants.items():
        seconds = measure(fn)
        print(f"{label:22s} {seconds * 1e3:8.3f} ms")


def bench_backward(device, rows, n, dtype):
    x = torch.randn(rows, n, device=device, requires_grad=True, dtype=dtype)
    w = torch.randn(n, device=device, requires_grad=True, dtype=dtype)
    g = torch.randn(rows, n, device=device, dtype=dtype)
    compiled_naive = torch.compile(naive)

    forwards = {
        "custom op": lambda x, w: torch.ops.rmsnorm.rmsnorm(x, w, EPS),
        "naive eager": naive,
        "F.rms_norm": lambda x, w: F.rms_norm(x, (n,), w, EPS),
        "torch.compile(naive)": compiled_naive,
    }
    if device == "cpu" and HAS_MLIR:
        forwards["mlir op"] = lambda x, w: torch.ops.mlir.rmsnorm(x, w, EPS)

    print("forward + backward")
    for label, forward in forwards.items():
        def step(forward=forward):
            return torch.autograd.grad(forward(x, w), (x, w), g)

        seconds = measure(step)
        print(f"{label:22s} {seconds * 1e3:8.3f} ms")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows, n = 8192, 4096

    name = torch.cuda.get_device_name() if device == "cuda" else "cpu"

    for dtype in [torch.float32, torch.float16]:
        print(f"{name}, shape ({rows}, {n}), {dtype}")
        bench_forward(device, rows, n, dtype)
        bench_backward(device, rows, n, dtype)


if __name__ == "__main__":
    main()
