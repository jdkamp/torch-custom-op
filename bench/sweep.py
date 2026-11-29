"""Sweep over row lengths at a constant total size, reported in GB/s"""
import torch
import torch._dynamo

import rmsnorm  # noqa: F401
from bench import EPS, measure, naive

TOTAL = 8192 * 4096
SIZES = [512, 1024, 2048, 4096, 8192, 16384]


def gbps(num_bytes, seconds):
    return num_bytes / seconds / 1e9


def sweep_one(n, dtype):
    rows = TOTAL // n
    x = torch.randn(rows, n, device="cuda", dtype=dtype)
    w = torch.randn(n, device="cuda", dtype=dtype)

    size = x.numel() * x.element_size()
    torch._dynamo.reset()
    compiled = torch.compile(naive, dynamic=False)
    t_clone = measure(lambda: x.clone())
    t_op = measure(lambda: torch.ops.rmsnorm.rmsnorm(x, w, EPS))
    t_compile = measure(lambda: compiled(x, w))

    # Backward alone, called directly without autograd.
    g = torch.randn(rows, n, device="cuda", dtype=dtype)
    t_bwd_op = measure(lambda: torch.ops.rmsnorm.rmsnorm_backward(g, x, w, EPS))

    # Forward + backward through autograd.
    xg = x.detach().requires_grad_()
    wg = w.detach().requires_grad_()
    t_fb_op = measure(lambda: torch.autograd.grad(
        torch.ops.rmsnorm.rmsnorm(xg, wg, EPS), (xg, wg), g))
    t_fb_compile = measure(lambda: torch.autograd.grad(
        compiled(xg, wg), (xg, wg), g))

    return {
        "n": n,
        "rows": rows,
        "fwd_op_gbps": gbps(2 * size, t_op),
        "fwd_clone_pct": t_clone / t_op * 100,
        "fwd_compile_gbps": gbps(2 * size, t_compile),
        "bwd_op_gbps": gbps(3 * size, t_bwd_op),
        "fb_op_ms": t_fb_op * 1e3,
        "fb_compile_ms": t_fb_compile * 1e3,
    }


def main():
    name = torch.cuda.get_device_name()
    print(f"{name}, {TOTAL} elements per tensor")

    for dtype in [torch.float32, torch.float16]:
        print(f"\n{dtype}")
        print(f"{'n':>6} {'rows':>6} | {'fwd op':>8} {'% clone':>8} {'fwd comp':>9} | "
              f"{'bwd op':>8} | {'f+b op':>8} {'f+b comp':>9}")
        print(f"{'':>6} {'':>6} | {'GB/s':>8} {'':>8} {'GB/s':>9} | "
              f"{'GB/s':>8} | {'ms':>8} {'ms':>9}")
        for n in SIZES:
            r = sweep_one(n, dtype)
            print(f"{r['n']:>6} {r['rows']:>6} | {r['fwd_op_gbps']:8.1f} "
                  f"{r['fwd_clone_pct']:7.0f}% {r['fwd_compile_gbps']:9.1f} | "
                  f"{r['bwd_op_gbps']:8.1f} | {r['fb_op_ms']:8.3f} {r['fb_compile_ms']:9.3f}")


if __name__ == "__main__":
    main()
