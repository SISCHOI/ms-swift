#!/bin/bash
# What MATE actually exposes: grouped GEMM, fused MoE pieces, and their signatures.
python3 - <<'PY'
import mate
names = [n for n in dir(mate) if not n.startswith("_")]
print("mate version:", getattr(mate, "__version__", "?"))
print("members:", names)
for mod_name in ("deep_gemm", "aot", "chunk_kda"):
    mod = getattr(mate, mod_name, None)
    if mod is None:
        continue
    sub = [n for n in dir(mod) if not n.startswith("_")]
    print(f"\n== mate.{mod_name} ({len(sub)} members):", sub[:40])
PY
echo "== signatures of grouping-relevant functions"
python3 - <<'PY'
import inspect
import mate
candidates = []
for parent_name in ("", "deep_gemm", "aot"):
    parent = mate if not parent_name else getattr(mate, parent_name, None)
    if parent is None:
        continue
    for name in dir(parent):
        if name.startswith("_"):
            continue
        low = name.lower()
        if any(key in low for key in ("group", "gemm", "moe", "swiglu", "silu", "gated", "wgrad", "dgrad")):
            obj = getattr(parent, name)
            if callable(obj):
                label = f"{parent_name + '.' if parent_name else ''}{name}"
                candidates.append((label, obj))
for label, obj in candidates[:24]:
    try:
        sig = str(inspect.signature(obj))
    except Exception:  # noqa: BLE001
        sig = "(?)"
    doc = (inspect.getdoc(obj) or "").split("\n")[0][:110]
    print(f"{label}{sig[:170]}")
    if doc:
        print(f"    {doc}")
PY
