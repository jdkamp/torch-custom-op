import shutil
import sys
from pathlib import Path

import pytest
import torch
import torch._dynamo
import torch.nn.functional as F

import rmsnorm  # noqa: F401

op = torch.ops.rmsnorm.rmsnorm
op_backward = torch.ops.rmsnorm.rmsnorm_backward
EPS = 1e-6

# The same ops compiled with MLIR (compiler/mlir/torch_op.py). Their tests are
# skipped if the rms dialect is not built or the MLIR tools are missing.
ROOT = Path(__file__).resolve().parents[1]
HAS_MLIR = (ROOT / "compiler/rms-dialect/build/rms-opt/rms-opt").exists() and bool(
    shutil.which("mlir-opt")
)
if HAS_MLIR:
    sys.path.insert(0, str(ROOT / "compiler/mlir"))
    import torch_op  # noqa: F401


BACKENDS = [
    "cpp",
    pytest.param("mlir", marks=pytest.mark.skipif(not HAS_MLIR, reason="MLIR not built")),
]


@pytest.fixture(params=BACKENDS)
def forward_op(request):
    """Ops that implement the forward pass: the C++ op and the MLIR-compiled one."""
    return torch.ops.mlir.rmsnorm if request.param == "mlir" else op


@pytest.fixture(params=BACKENDS)
def backward_op(request):
    """Ops that implement the backward pass: the C++ op and the MLIR-compiled one."""
    return torch.ops.mlir.rmsnorm_backward if request.param == "mlir" else op_backward


SHAPES = [(8,), (4, 16), (3, 5, 512), (2, 4096), (0, 8), (3, 0)]
DTYPES = [torch.float32, torch.float64]
HALF_DTYPES = [torch.float16, torch.bfloat16]


# Forward correctness

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
def test_matches_reference(forward_op, shape, dtype):
    x = torch.randn(shape, dtype=dtype)
    w = torch.randn(shape[-1], dtype=dtype)
    torch.testing.assert_close(forward_op(x, w, EPS), F.rms_norm(x, (shape[-1],), w, EPS))


@pytest.mark.parametrize("dtype", HALF_DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
def test_matches_reference_half(forward_op, shape, dtype):
    x = torch.randn(shape, dtype=dtype)
    w = torch.randn(shape[-1], dtype=dtype)
    # Reference in float32, rounded once at the end like the op.
    expected = F.rms_norm(x.float(), (shape[-1],), w.float(), EPS).to(dtype)
    torch.testing.assert_close(forward_op(x, w, EPS), expected)


def test_non_contiguous_input(forward_op):
    x = torch.randn(4, 16).t()
    w = torch.randn(4)
    torch.testing.assert_close(forward_op(x, w, EPS), F.rms_norm(x, (4,), w, EPS))


@pytest.mark.parametrize(
    "x, w, match",
    [
        (torch.randn(2, 4), torch.ones(3), "does not match"),
        (torch.randn(2, 4), torch.ones(2, 4), "must be 1-D"),
        (torch.randn(2, 4), torch.ones(4, dtype=torch.float64), "dtype mismatch"),
        (torch.tensor(1.0), torch.ones(1), "at least 1 dimension"),
        (torch.ones(2, 3, dtype=torch.int64), torch.ones(3, dtype=torch.int64), "not implemented"),
    ],
)
def test_invalid_inputs(x, w, match):
    with pytest.raises(RuntimeError, match=match):
        op(x, w, EPS)


# Backward correctness

# The many-rows shape checks that grad_weight is summed without precision loss.
@pytest.mark.parametrize("dtype", DTYPES + HALF_DTYPES)
@pytest.mark.parametrize("shape", SHAPES + [(256, 64)])
def test_backward_matches_reference(backward_op, shape, dtype):
    g = torch.randn(shape, dtype=dtype)
    x = torch.randn(shape, dtype=dtype)
    w = torch.randn(shape[-1], dtype=dtype)

    # Reference: autograd through F.rms_norm in float64, rounded once at the end.
    x64 = x.double().requires_grad_()
    w64 = w.double().requires_grad_()
    F.rms_norm(x64, (shape[-1],), w64, EPS).backward(g.double())

    gx, gw = backward_op(g, x, w, EPS)
    torch.testing.assert_close(gx, x64.grad.to(dtype))
    torch.testing.assert_close(gw, w64.grad.to(dtype))


@pytest.mark.parametrize("shape", [(8,), (3, 8), (2, 4, 16)])
def test_gradcheck(forward_op, shape):
    x = torch.randn(shape, dtype=torch.float64, requires_grad=True)
    w = torch.randn(shape[-1], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a, b: forward_op(a, b, EPS), (x, w))


@pytest.mark.parametrize("which", ["x", "weight"])
def test_partial_grad(forward_op, which):
    x = torch.randn(3, 8, dtype=torch.float64, requires_grad=which == "x")
    w = torch.randn(8, dtype=torch.float64, requires_grad=which == "weight")
    forward_op(x, w, EPS).sum().backward()
    assert (x.grad is not None) == (which == "x")
    assert (w.grad is not None) == (which == "weight")


# opcheck

@pytest.mark.parametrize("dtype", DTYPES + HALF_DTYPES)
@pytest.mark.parametrize("shape", [(8,), (3, 8), (2, 4, 16)])
@pytest.mark.parametrize("requires_grad", [False, True])
def test_opcheck_forward(forward_op, shape, dtype, requires_grad):
    x = torch.randn(shape, dtype=dtype, requires_grad=requires_grad)
    w = torch.randn(shape[-1], dtype=dtype, requires_grad=requires_grad)
    torch.library.opcheck(forward_op.default, (x, w, EPS))


@pytest.mark.parametrize("dtype", DTYPES + HALF_DTYPES)
@pytest.mark.parametrize("shape", [(8,), (3, 8), (2, 4, 16)])
def test_opcheck_backward(backward_op, shape, dtype):
    g = torch.randn(shape, dtype=dtype)
    x = torch.randn(shape, dtype=dtype)
    w = torch.randn(shape[-1], dtype=dtype)
    torch.library.opcheck(backward_op.default, (g, x, w, EPS))


# torch.compile

def test_compile_fullgraph_forward_and_backward(forward_op):
    def fn(x, w):
        return forward_op(x, w, EPS) * 2 + 1

    torch._dynamo.reset()
    x = torch.randn(4, 64, requires_grad=True)
    w = torch.randn(64, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()
    w_ref = w.detach().clone().requires_grad_()

    y = torch.compile(fn, fullgraph=True)(x, w)
    y.sum().backward()

    y_ref = fn(x_ref, w_ref)
    y_ref.sum().backward()

    torch.testing.assert_close(y, y_ref)
    torch.testing.assert_close(x.grad, x_ref.grad)
    torch.testing.assert_close(w.grad, w_ref.grad)
