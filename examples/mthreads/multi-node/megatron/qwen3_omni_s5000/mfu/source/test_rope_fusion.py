"""Does fusing the rope arithmetic pay off on this stack, eagerly or through torch.compile?

The R74 report replaces the PyTorch rotation (which materialises the products, the rolled half and
the concatenation) with a fused kernel and records 3.373 -> 1.032 ms per layer pass. Before writing
a kernel by hand, check what torch.compile already gives us here: it is available on this image and
produced bit-identical output on a rope-shaped function.

Shapes from the model: 8192 packed tokens, 32 query heads and 4 key-value heads at head width 128,
bf16, forward and backward. Variants:
  eager   : q*cos + rotate_half(q)*sin, exactly what Megatron does
  paired  : chunk into halves, two outputs, no roll -- one materialisation less
  compiled: torch.compile over the paired form
Checks every variant against the eager result, then times forward+backward.

    python3 test_rope_fusion.py
"""
import time

import torch
import torch_musa  # noqa: F401

S, HQ, HKV, D = 8192, 32, 4, 128
dev = torch.device("musa:0")
torch.manual_seed(0)


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def eager(q, k, cos, sin):
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


def paired(q, k, cos, sin):
    def one(x):
        x1, x2 = x.chunk(2, dim=-1)
        c1, s1 = cos[..., :D // 2], sin[..., :D // 2]
        return torch.cat((x1 * c1 - x2 * s1, x2 * c1 + x1 * s1), dim=-1)
    return one(q), one(k)


def make_inputs():
    q = (torch.randn(S, HQ, D, device=dev) * 0.5).to(torch.bfloat16).requires_grad_()
    k = (torch.randn(S, HKV, D, device=dev) * 0.5).to(torch.bfloat16).requires_grad_()
    # cos/sin of a single position broadcast over heads, as the model supplies them
    cos = (torch.randn(S, 1, D // 2, device=dev) * 0.3).to(torch.bfloat16)
    sin = (torch.randn(S, 1, D // 2, device=dev) * 0.3).to(torch.bfloat16)
    cos = torch.cat((cos, cos), dim=-1)
    sin = torch.cat((sin, sin), dim=-1)
    return q, k, cos, sin


def run_pair(q, k, cos, sin, fn):
    qo, ko = fn(q, k, cos, sin)
    loss = qo.float().pow(2).sum() + ko.float().pow(2).sum()
    loss.backward()
    grads = (q.grad.clone(), k.grad.clone())
    q.grad = None
    k.grad = None
    return qo.detach(), ko.detach(), grads


def main():
    q, k, cos, sin = make_inputs()
    torch.musa.synchronize()

    ref_q, ref_k, ref_grads = run_pair(q, k, cos, sin, eager)
    for name, fn in (("paired", paired), ("compiled", torch.compile(paired))):
        oq, ok, grads = run_pair(q, k, cos, sin, fn)
        dq = (oq.float() - ref_q.float()).abs().max()
        dk = (ok.float() - ref_k.float()).abs().max()
        dg = max((grads[0].float() - ref_grads[0].float()).abs().max(),
                 (grads[1].float() - ref_grads[1].float()).abs().max())
        print(f"{name:9s} max diff: out {float(dq):.3e} / {float(dk):.3e}, grad {float(dg):.3e}")

    def timeit(fn, name, iters=5):
        run_pair(q, k, cos, sin, fn)              # warm up (and compile)
        torch.musa.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            run_pair(q, k, cos, sin, fn)
        torch.musa.synchronize()
        dt = (time.perf_counter() - t0) / iters
        print(f"{name:9s} fwd+bwd {dt * 1e3:7.3f} ms")
        return dt

    base = timeit(eager, "eager")
    for name, fn in (("paired", paired), ("compiled", torch.compile(paired))):
        dt = timeit(fn, name)
        print(f"{name:9s} speedup {base / dt:.2f}x")


if __name__ == "__main__":
    main()
