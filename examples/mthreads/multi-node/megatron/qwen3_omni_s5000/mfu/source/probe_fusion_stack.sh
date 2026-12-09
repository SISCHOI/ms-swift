#!/bin/bash
# Can we fuse a kernel on this stack at all: Triton for MUSA, torch.compile, and a fused elementwise
# smoke test? Decides whether the rope fusion is written as a kernel or as a torch rewrite.
python3 - <<'PY'
import importlib, sys
for mod in ("triton", "torch_musa", "torch"):
    try:
        m = importlib.import_module(mod)
        print(f"{mod}: {getattr(m, '__version__', '?')}")
    except Exception as exc:
        print(f"{mod}: MISSING ({type(exc).__name__}: {str(exc)[:80]})")
try:
    import triton.language as tl
    print("triton.language ok")
    # which backends does triton know?
    try:
        from triton.backends import backends
        print("triton backends:", sorted(backends.keys()))
    except Exception as exc:
        print("triton backends unreadable:", type(exc).__name__)
except Exception as exc:
    print("triton.language MISSING:", type(exc).__name__)
try:
    import torch
    print("inductor available:", hasattr(torch, "_dynamo"))
    print("torch.compile exists:", hasattr(torch, "compile"))
except Exception as exc:
    print("torch:", exc)
PY
echo "== a fused Triton vector kernel on MUSA"
python3 - <<'PY' 2>&1 | tail -n 5
import torch
try:
    import torch_musa  # noqa: F401
    import triton
    import triton.language as tl
except Exception as exc:
    print("SKIP no triton:", type(exc).__name__, str(exc)[:120]); raise SystemExit

@triton.jit
def add1(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(y_ptr + offs, x + 1.0, mask=mask)

x = torch.arange(1024, dtype=torch.float32, device="musa")
y = torch.empty_like(x)
try:
    add1[(4,)](x, y, 1024, BLOCK=256)
    torch.musa.synchronize()
    print("triton kernel ran, max diff", float((y - x - 1).abs().max()))
except Exception as exc:
    print("triton kernel FAILED:", type(exc).__name__, str(exc)[:200])
PY
echo "== torch.compile on a rope-shaped elementwise function"
python3 - <<'PY' 2>&1 | tail -n 6
import torch
import torch_musa  # noqa: F401

def rope(x, cos, sin):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)

x = torch.randn(64, 32, 128, device="musa")
c = torch.randn(64, 1, 64, device="musa"); s = torch.randn(64, 1, 64, device="musa")
try:
    f = torch.compile(rope)
    out = f(x, c, s)
    torch.musa.synchronize()
    ref = rope(x, c, s)
    print("torch.compile ok, max diff", float((out - ref).abs().max()))
except Exception as exc:
    print("torch.compile FAILED:", type(exc).__name__, str(exc)[:200])
PY
