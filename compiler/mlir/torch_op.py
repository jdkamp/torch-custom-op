"""torch.ops.mlir.rmsnorm and rmsnorm_backward: RMSNorm and its gradients compiled
with the MLIR pipeline in this folder.

Each combination of op, shape, dtype and eps is compiled once with lower.sh. The
results are cached in out/cache/, delete that folder after changing the
pipeline or the rms dialect.
"""
import ctypes
import subprocess
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
CACHE = HERE / "out" / "cache"

MLIR_TYPES = {
    torch.float32: "f32",
    torch.float64: "f64",
    torch.float16: "f16",
    torch.bfloat16: "bf16",
}

# The functions to compile, by name. Like ../rms-dialect/test/norm.mlir and
# norm_grad.mlir with shape, type and eps filled in, but the results are written
# into the last arguments (destination-passing style), so the caller passes the
# output tensors and nothing is copied.
# {{ and }} are literal braces in str.format
TEMPLATES = {
    "rmsnorm": """\
func.func @rmsnorm(%x: tensor<{rows}x{n}x{t}>, %w: tensor<{n}x{t}>, %out: memref<{rows}x{n}x{t}>) attributes {{llvm.emit_c_interface}} {{
  %y = rms.norm %x, %w {{eps = {eps:.9e} : f32}} : tensor<{rows}x{n}x{t}>, tensor<{n}x{t}> -> tensor<{rows}x{n}x{t}>
  bufferization.materialize_in_destination %y in restrict writable %out : (tensor<{rows}x{n}x{t}>, memref<{rows}x{n}x{t}>) -> ()
  return
}}
""",
    "rmsnorm_backward": """\
func.func @rmsnorm_backward(%g: tensor<{rows}x{n}x{t}>, %x: tensor<{rows}x{n}x{t}>, %w: tensor<{n}x{t}>, %out_x: memref<{rows}x{n}x{t}>, %out_w: memref<{n}x{t}>) attributes {{llvm.emit_c_interface}} {{
  %gx, %gw = rms.norm_grad %g, %x, %w {{eps = {eps:.9e} : f32}} : tensor<{rows}x{n}x{t}>, tensor<{rows}x{n}x{t}>, tensor<{n}x{t}> -> tensor<{rows}x{n}x{t}>, tensor<{n}x{t}>
  bufferization.materialize_in_destination %gx in restrict writable %out_x : (tensor<{rows}x{n}x{t}>, memref<{rows}x{n}x{t}>) -> ()
  bufferization.materialize_in_destination %gw in restrict writable %out_w : (tensor<{n}x{t}>, memref<{n}x{t}>) -> ()
  return
}}
""",
}

# Libraries already loaded in this process, by (name, rows, n, dtype, eps, fuse).
_libs = {}


def _compile(name, rows, n, dtype, eps, fuse):
    """Compile (or load from the cache) the library for one op, shape and dtype."""
    key = (name, rows, n, dtype, eps, fuse)
    if key not in _libs:
        t = MLIR_TYPES[dtype]
        variant = "fused" if fuse else "plain"
        out = CACHE / name / f"{t}_{rows}x{n}_eps{eps:g}_{variant}"
        lib = out / "librmsnorm.dylib"
        if not lib.exists():
            out.mkdir(parents=True, exist_ok=True)
            src = out / "input.mlir"
            src.write_text(TEMPLATES[name].format(rows=rows, n=n, t=t, eps=eps))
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


def _check(x, weight):
    """The compiled code trusts its arguments, so reject what it cannot handle."""
    if x.dtype not in MLIR_TYPES:
        raise TypeError(f"mlir: unsupported dtype {x.dtype}")
    if weight.dtype != x.dtype:
        raise TypeError(f"mlir: dtype mismatch, x is {x.dtype}, weight is {weight.dtype}")
    if x.dim() < 1 or weight.shape != x.shape[-1:]:
        raise ValueError(
            f"mlir: weight shape {tuple(weight.shape)} does not match x shape {tuple(x.shape)}"
        )


def _call(name, inputs, outputs, eps, fuse):
    """Run the compiled function `name`. outputs[0] has the 2-D shape of x."""
    rows, n = outputs[0].shape
    if fuse is None:
        # The fuse scripts split each row into steps of 32 elements.
        fuse = n % 32 == 0
    lib = _compile(name, rows, n, outputs[0].dtype, eps, fuse)
    refs = [_to_memref(t) for t in (*inputs, *outputs)]
    getattr(lib, f"_mlir_ciface_{name}")(*[ctypes.byref(m) for m in refs])


def run(x, weight, eps, fuse=None):
    """RMSNorm with the compiled library.

    fuse=None applies fuse.mlir when the row length allows it, like the op.
    fuse=False skips it, so bench/bench.py can show what fusion brings.
    """
    _check(x, weight)
    # Nothing to compute, and n = 0 would divide by zero.
    if x.numel() == 0:
        return x.new_empty(x.shape)
    # The compiled code expects a contiguous 2-D x, like the C++ op internally.
    x2 = x.contiguous().reshape(-1, x.shape[-1])
    y = torch.empty_like(x2)
    _call("rmsnorm", (x2, weight.contiguous()), (y,), eps, fuse)
    return y.reshape(x.shape)


def run_backward(grad_out, x, weight, eps, fuse=None):
    """Gradients of RMSNorm with the compiled library. fuse works as in run()."""
    _check(x, weight)
    if grad_out.dtype != x.dtype or grad_out.shape != x.shape:
        raise ValueError("mlir: grad_out must have the shape and dtype of x")
    # Without rows, grad_weight is an empty sum.
    if x.numel() == 0:
        return x.new_empty(x.shape), weight.new_zeros(weight.shape)
    n = x.shape[-1]
    g2 = grad_out.contiguous().reshape(-1, n)
    x2 = x.contiguous().reshape(-1, n)
    w = weight.contiguous()
    grad_x, grad_weight = torch.empty_like(x2), torch.empty_like(w)
    _call("rmsnorm_backward", (g2, x2, w), (grad_x, grad_weight), eps, fuse)
    return grad_x.reshape(x.shape), grad_weight


@torch.library.custom_op("mlir::rmsnorm", mutates_args=(), device_types="cpu")
def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return run(x, weight, eps)


@rmsnorm.register_fake
def _(x, weight, eps):
    return x.new_empty(x.shape)


# The backward is a separate op so torch.compile can trace it.
@torch.library.custom_op("mlir::rmsnorm_backward", mutates_args=(), device_types="cpu")
def rmsnorm_backward(
    grad_out: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    return run_backward(grad_out, x, weight, eps)


@rmsnorm_backward.register_fake
def _(grad_out, x, weight, eps):
    return x.new_empty(x.shape), weight.new_empty(weight.shape)


def _setup_context(ctx, inputs, output):
    x, weight, eps = inputs
    ctx.save_for_backward(x, weight)
    ctx.eps = eps


def _backward(ctx, grad_out):
    x, weight = ctx.saved_tensors
    grad_x, grad_weight = rmsnorm_backward(grad_out, x, weight, ctx.eps)
    return (
        grad_x if ctx.needs_input_grad[0] else None,
        grad_weight if ctx.needs_input_grad[1] else None,
        None,  # eps
    )


rmsnorm.register_autograd(_backward, setup_context=_setup_context)
