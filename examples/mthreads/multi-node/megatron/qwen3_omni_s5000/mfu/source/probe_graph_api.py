"""Capture and replay through the MUSA graph API this build actually exposes.

torch.musa.MUSAGraph + torch.musa.graph(g). Megatron's own capture path builds
torch.cuda.CUDAGraph(), which on this build raises "Tried to instantiate dummy base class", so
this probe answers whether a capture path could be written against MUSA directly.
"""
import torch
import torch_musa  # noqa: F401

dev = torch.device("musa:0")
a = torch.randn(1 << 20, device=dev)
b = torch.empty_like(a)
print("MUSAGraph present:", hasattr(torch.musa, "MUSAGraph"))
try:
    g = torch.musa.MUSAGraph()
    print("constructed MUSAGraph:", type(g).__name__)
except Exception as exc:  # noqa: BLE001
    print("MUSAGraph construction failed:", repr(exc)[:160])
    raise SystemExit(0)

try:
    b.copy_(a)
    torch.musa.synchronize()
    with torch.musa.graph(g):
        for _ in range(4):
            b.copy_(a)
    torch.musa.synchronize()
    print("captured a 4-call body")
    b.zero_()
    torch.musa.synchronize()
    g.replay()
    torch.musa.synchronize()
    print("replay max|b-a| =", float((b - a).abs().max()))
except Exception as exc:  # noqa: BLE001
    print("capture/replay failed:", repr(exc)[:220])

# a real transformer-ish block: linear + layernorm + gelu, as the attention path would be
torch.manual_seed(0)
x = torch.randn(4096, 2048, device=dev, dtype=torch.bfloat16)
w = torch.randn(2048, 2048, device=dev, dtype=torch.bfloat16) * 0.02
ln_w = torch.randn(2048, device=dev, dtype=torch.bfloat16)
ln_b = torch.randn(2048, device=dev, dtype=torch.bfloat16)
out = torch.empty_like(x)


def block():
    y = torch.nn.functional.linear(x, w)
    y = torch.nn.functional.layer_norm(y, (2048,), ln_w, ln_b)
    out.copy_(torch.nn.functional.gelu(y))


block(); torch.musa.synchronize()
try:
    g2 = torch.musa.MUSAGraph()
    with torch.musa.graph(g2):
        block()
    torch.musa.synchronize()
    ref = out.clone()
    out.zero_(); torch.musa.synchronize()
    g2.replay(); torch.musa.synchronize()
    print("block capture/replay rel =", float((out - ref).float().norm() / ref.float().norm()))
except Exception as exc:  # noqa: BLE001
    print("block capture/replay failed:", repr(exc)[:220])
