"""Run the MLIR-compiled rmsnorm and compare it with torch.ops.rmsnorm.rmsnorm.

Usage: python check.py out/librmsnorm.dylib   (after ./lower.sh ../rms-dialect/test/norm.mlir)
"""
import ctypes
import sys

import numpy as np
import torch

import rmsnorm  # noqa: F401

ROWS, N = 8192, 4096  # must match the tensor shapes in norm.mlir
EPS = 1e-6      # must match eps in norm.mlir


def memref_descriptor(rank):
    """C layout of an MLIR memref: {allocated, aligned, offset, sizes[rank], strides[rank]}."""
    class MemRef(ctypes.Structure):
        _fields_ = [
            ("allocated", ctypes.c_void_p),  # pointer from malloc, used to free
            ("aligned", ctypes.c_void_p),    # pointer to the first element
            ("offset", ctypes.c_int64),      # in elements, from aligned
            ("sizes", ctypes.c_int64 * rank),
            ("strides", ctypes.c_int64 * rank),  # in elements, not bytes
        ]
    return MemRef


def to_memref(a):
    """Describe a numpy array as a memref without copying it."""
    m = memref_descriptor(a.ndim)()
    m.allocated = m.aligned = a.ctypes.data
    m.offset = 0
    m.sizes[:] = a.shape
    m.strides[:] = [s // a.itemsize for s in a.strides]
    return m


def main():
    lib = ctypes.CDLL(sys.argv[1])

    x = np.random.randn(ROWS, N).astype(np.float32)
    w = np.random.randn(N).astype(np.float32)

    # The returned memref is written into the first argument.
    out = memref_descriptor(2)()
    x_ref, w_ref = to_memref(x), to_memref(w)
    lib._mlir_ciface_rmsnorm(ctypes.byref(out), ctypes.byref(x_ref), ctypes.byref(w_ref))

    data = ctypes.cast(out.aligned, ctypes.POINTER(ctypes.c_float))
    y = torch.from_numpy(np.ctypeslib.as_array(data, shape=(ROWS, N)).copy())
    # The output was allocated with malloc inside the library.
    ctypes.CDLL(None).free(ctypes.c_void_p(out.allocated))

    expected = torch.ops.rmsnorm.rmsnorm(torch.from_numpy(x), torch.from_numpy(w), EPS)
    torch.testing.assert_close(y, expected)
    print(f"match, max abs diff {(y - expected).abs().max().item():.2e}")


if __name__ == "__main__":
    main()
