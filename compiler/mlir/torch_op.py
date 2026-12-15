"""torch.ops.mlir.rmsnorm: RMSNorm compiled with the MLIR pipeline in this folder.

Each combination of shape, dtype and eps is compiled once with lower.sh. The
results are cached in out/cache/, delete that folder after changing the
pipeline or the rms dialect.
"""
import ctypes
import subprocess
from pathlib import Path

import torch

import rmsnorm  # noqa: F401 (registers the C++ backward used below)

HERE = Path(__file__).resolve().parent
CACHE = HERE / "out" / "cache"

MLIR_TYPES = {
    torch.float32: "f32",
    torch.float64: "f64",
    torch.float16: "f16",
    torch.bfloat16: "bf16",
}

# Like ../rms-dialect/test/norm.mlir with shape, type and eps filled in, but the
# result is written into %out (destination-passing style), so the caller passes
# the output tensor and nothing is copied.
# {{ and }} are literal braces in str.format
TEMPLATE = """\
func.func @rmsnorm(%x: tensor<{rows}x{n}x{t}>, %w: tensor<{n}x{t}>, %out: memref<{rows}x{n}x{t}>) attributes {{llvm.emit_c_interface}} {{
  %y = rms.norm %x, %w {{eps = {eps:.9e} : f32}} : tensor<{rows}x{n}x{t}>, tensor<{n}x{t}> -> tensor<{rows}x{n}x{t}>
  bufferization.materialize_in_destination %y in restrict writable %out : (tensor<{rows}x{n}x{t}>, memref<{rows}x{n}x{t}>) -> ()
  return
}}
"""

# Libraries already loaded in this process, by (rows, n, dtype, eps, fuse).
_libs = {}


def _compile(rows, n, dtype, eps, fuse):
    """Compile (or load from the cache) the library for one shape and dtype."""
    key = (rows, n, dtype, eps, fuse)
    if key not in _libs:
        t = MLIR_TYPES[dtype]
        variant = "fused" if fuse else "plain"
        out = CACHE / f"{t}_{rows}x{n}_eps{eps:g}_{variant}"
        lib = out / "librmsnorm.dylib"
        if not lib.exists():
            out.mkdir(parents=True, exist_ok=True)
            src = out / "input.mlir"
            src.write_text(TEMPLATE.format(rows=rows, n=n, t=t, eps=eps))
            cmd = [str(HERE / "lower.sh"), "--out", str(out), str(src)]
            if fuse:
                cmd.insert(1, "--fuse")
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"lower.sh failed:\n{res.stderr}")
        _libs[key] = ctypes.CDLL(str(lib))
    return _libs[key]


def _memref_type(rank):
    """C layout of an MLIR memref: {allocated, aligned, offset, sizes[rank], strides[rank]}."""
    class MemRef(ctypes.Structure):
        _fields_ = [
            ("allocated", ctypes.c_void_p),
            ("aligned", ctypes.c_void_p),
            ("offset", ctypes.c_int64),
            ("sizes", ctypes.c_int64 * rank),
            ("strides", ctypes.c_int64 * rank),  # in elements, not bytes
        ]
    return MemRef


def _to_memref(t):
    """Describe a tensor as a memref without copying it."""
    m = _memref_type(t.dim())()
    m.allocated = m.aligned = t.data_ptr()
    m.offset = 0
    m.sizes[:] = t.shape
    m.strides[:] = t.stride()
    return m


def run(x, weight, eps, fuse=None):
    """RMSNorm with the compiled library.

    fuse=None applies fuse.mlir when the row length allows it, like the op.
    fuse=False skips it, so bench/bench.py can show what fusion brings.
    """
    if x.dtype not in MLIR_TYPES:
        raise TypeError(f"mlir::rmsnorm: unsupported dtype {x.dtype}")
    # Nothing to compute, and n = 0 would divide by zero.
    if x.numel() == 0:
        return x.new_empty(x.shape)
    # The compiled code expects a contiguous 2-D x, like the C++ op internally.
    n = x.shape[-1]
    x2 = x.contiguous().reshape(-1, n)
    w = weight.contiguous()
    if fuse is None:
        # fuse.mlir splits each row into steps of 32 elements.
        fuse = n % 32 == 0
    lib = _compile(x2.shape[0], n, x.dtype, eps, fuse)

    # The result is written into y.
    y = torch.empty_like(x2)
    x_ref, w_ref, y_ref = _to_memref(x2), _to_memref(w), _to_memref(y)
    lib._mlir_ciface_rmsnorm(ctypes.byref(x_ref), ctypes.byref(w_ref), ctypes.byref(y_ref))
    return y.reshape(x.shape)


@torch.library.custom_op("mlir::rmsnorm", mutates_args=(), device_types="cpu")
def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return run(x, weight, eps)


@rmsnorm.register_fake
def _(x, weight, eps):
    return x.new_empty(x.shape)


def _setup_context(ctx, inputs, output):
    x, weight, eps = inputs
    ctx.save_for_backward(x, weight)
    ctx.eps = eps


# The backward is still the C++ op; only the forward is compiled with MLIR.
def _backward(ctx, grad_out):
    x, weight = ctx.saved_tensors
    grad_x, grad_weight = torch.ops.rmsnorm.rmsnorm_backward(
        grad_out.contiguous(), x, weight, ctx.eps
    )
    return (
        grad_x if ctx.needs_input_grad[0] else None,
        grad_weight if ctx.needs_input_grad[1] else None,
        None,  # eps
    )


rmsnorm.register_autograd(_backward, setup_context=_setup_context)
