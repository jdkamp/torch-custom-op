"""Time the MLIR-compiled rmsnorm (plain and fused) against PyTorch on one CPU thread.

Usage: python bench_cpu.py   (after ./lower.sh and ./lower.sh --fuse)
"""
import ctypes
import time

import numpy as np
import torch
import torch.nn.functional as F

import rmsnorm  # noqa: F401
from check import EPS, N, ROWS, memref_descriptor, to_memref

REPS = 10


def measure(fn):
    """Median wall time in ms, after one warm-up call."""
    fn()
    times = []
    for _ in range(REPS):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return np.median(times) * 1e3


def mlir_variant(path, x, w):
    lib = ctypes.CDLL(path)
    libc = ctypes.CDLL(None)
    x_ref, w_ref = to_memref(x), to_memref(w)

    def run():
        out = memref_descriptor(2)()
        lib._mlir_ciface_rmsnorm(ctypes.byref(out), ctypes.byref(x_ref), ctypes.byref(w_ref))
        libc.free(ctypes.c_void_p(out.allocated))

    return run


def main():
    # The MLIR code is single-threaded, so PyTorch gets one thread too.
    torch.set_num_threads(1)

    x = np.random.randn(ROWS, N).astype(np.float32)
    w = np.random.randn(N).astype(np.float32)
    xt, wt = torch.from_numpy(x), torch.from_numpy(w)

    variants = {
        "x.clone() (ceiling)": lambda: xt.clone(),
        "mlir plain": mlir_variant("out/librmsnorm.dylib", x, w),
        "mlir fused": mlir_variant("out/fused/librmsnorm.dylib", x, w),
        "custom op (cpu)": lambda: torch.ops.rmsnorm.rmsnorm(xt, wt, EPS),
        "F.rms_norm": lambda: F.rms_norm(xt, (N,), wt, EPS),
    }

    print(f"cpu, 1 thread, shape ({ROWS}, {N}), float32")
    for label, fn in variants.items():
        print(f"{label:20s} {measure(fn):8.2f} ms")


if __name__ == "__main__":
    main()
