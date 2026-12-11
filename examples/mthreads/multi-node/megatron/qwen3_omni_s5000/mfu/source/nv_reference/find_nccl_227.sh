#!/bin/bash
# Locate a 2.27.x libnccl that both hosts can use. Only read-only lookups.
echo "host=$(hostname)"
python3 - <<'PY'
import os, glob, torch, ctypes
root = os.path.dirname(torch.__file__)
print("torch root:", root)
seen = set()
for base in (os.path.join(root, "..", "nvidia"), "/data/NFS_Storage/mccxadmin", "/usr/local/lib", "/home/mccxadmin/.local"):
    for p in glob.glob(os.path.join(base, "**", "libnccl.so.2"), recursive=True)[:6]:
        rp = os.path.realpath(p)
        if rp in seen: continue
        seen.add(rp)
        try:
            v = ctypes.CDLL(rp).ncclGetVersion()
            print(f"  {v//10000}.{(v//100)%100}.{v%100}  {rp}")
        except Exception as e:
            print(f"  ???  {rp}  ({type(e).__name__})")
PY
echo "--- /data shared mount visible:"; ls -d /data/NFS_Storage/mccxadmin 2>/dev/null && df -h /data 2>/dev/null | tail -n1
