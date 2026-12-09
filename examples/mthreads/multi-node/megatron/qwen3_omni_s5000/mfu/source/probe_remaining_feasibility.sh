#!/bin/bash
# Feasibility probes for the two remaining report items: MATE grouped GEMM, and the layout copies
# inside TE's flash-attention wrapper.
echo "== MATE availability"
python3 - <<'PY'
for name in ("mate", "mate_pytorch", "mthreads_mate"):
    try:
        mod = __import__(name)
        print(f"{name}: {getattr(mod, '__version__', 'present')}")
        print("  members:", [m for m in dir(mod) if not m.startswith("_")][:12])
    except Exception as exc:
        print(f"{name}: missing ({type(exc).__name__})")
PY
echo "== TE flash attention wrapper: layout copies"
python3 - <<'PY'
import inspect, glob, os
import transformer_engine.pytorch as te
try:
    from transformer_engine.pytorch.attention import dot_product_attention as dpa
    src = inspect.getsource(dpa)
    for i, line in enumerate(src.splitlines(), 1):
        if any(key in line for key in (".transpose(", "contiguous()", "permute", "torch.empty_like", "reshape(")):
            print(f"  dpa L{i}: {line.strip()[:150]}")
except Exception as exc:
    print("  dpa source unavailable:", type(exc).__name__, str(exc)[:120])
PY
echo "== TE mudnn/native attention backend presence"
python3 - <<'PY'
import inspect
try:
    from transformer_engine.pytorch.attention import dot_product_attention as dpa
    src = inspect.getsource(dpa)
    for token in ("flash_attn", "mudnn", "mudnn_attn", "_flash_attention", "cu_seqlens"):
        print(f"  {token}: {src.count(token)}")
except Exception as exc:
    print("  unavailable:", type(exc).__name__)
PY
