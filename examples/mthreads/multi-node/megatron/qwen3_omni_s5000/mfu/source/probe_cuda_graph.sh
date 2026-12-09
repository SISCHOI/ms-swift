#!/bin/bash
# Is graph capture usable at all on this MUSA build, and can Megatron's capture path even build
# its objects? Megatron core/transformer/cuda_graphs.py uses torch.cuda.CUDAGraph, torch.cuda.Event,
# torch.cuda.Stream, torch._C._cuda_endAllocateToPool and torch.cuda.memory_stats.
docker run --rm --runtime=mthreads --network=host -e MTHREADS_VISIBLE_DEVICES=0 -e MUSA_VISIBLE_DEVICES=0 \
  --entrypoint bash dockerhub.kubekey.local/his-test/training-suite:v2.2.0 -c '
python3 - <<PY 2>&1 | grep -e "^\[" -e "capture" -e "Error"
import torch, torch_musa
dev = torch.device("musa:0")
print("[probe] torch.cuda.CUDAGraph() ->", end=" ")
try:
    torch.cuda.CUDAGraph(); print("ok")
except Exception as e:
    print("FAILS:", repr(e)[:120])
print("[probe] torch.musa.graph present:", hasattr(torch.musa, "graph"), "| make_graphed_callables:", hasattr(torch.musa, "make_graphed_callables"))

# a tiny capture through torch.musa.graph: 4 launches of a memcpy-ish kernel
a = torch.randn(1 << 20, device=dev); b = torch.empty_like(a)
f = lambda: b.copy_(a)
f(); torch.musa.synchronize()
try:
    g = torch.musa.CUDAGraph() if hasattr(torch.musa, "CUDAGraph") else None
    print("[capture] torch.musa.CUDAGraph:", type(g).__name__ if g else "absent")
except Exception as e:
    print("[capture] torch.musa.CUDAGraph construct fails:", repr(e)[:140])

try:
    torch.musa.synchronize()
    with torch.musa.graph() as captured:
        for _ in range(4):
            f()
    torch.musa.synchronize()
    print("[capture] torch.musa.graph captured a 4-call body ok (graph object:", type(captured).__name__, ")")
    b.zero_(); torch.musa.synchronize()
    captured.replay(); torch.musa.synchronize()
    print("[capture] replay ok, max|b-a| =", float((b - a).abs().max()))
except Exception as e:
    print("[capture] torch.musa.graph capture failed:", repr(e)[:200])

# Megatron needs these to exist for its own capture path
for name in ("Event", "Stream", "memory_stats", "current_stream", "set_stream"):
    print(f"[probe] torch.cuda.{name} present:", hasattr(torch.cuda, name))
print("[probe] torch._C._cuda_endAllocateToPool present:", hasattr(torch._C, "_cuda_endAllocateToPool"))
PY
' 2>&1 | grep -v -e "Error loading" -e WARNING -e Overriding
