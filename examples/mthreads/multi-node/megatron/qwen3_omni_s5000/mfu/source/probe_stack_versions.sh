#!/bin/bash
# Container-side stack versions, to tell apart the host driver (upgraded 3.3.8 -> 3.3.10) from the
# container stack (MUSA SDK / MCCL / torch_musa), which may or may not have moved with it.
echo "-- /usr/local/musa"
ls -l /usr/local/musa 2>/dev/null | head -n 2
for f in /usr/local/musa/version /usr/local/musa/version.txt /usr/local/musa/VERSION; do
  [ -f "$f" ] && echo "$f: $(cat "$f")"
done
echo "-- mcc / mccl"
mcc --version 2>/dev/null | head -n 2
ls /usr/local/musa/lib/libmccl* 2>/dev/null | head -n 3
strings /usr/local/musa/lib/libmccl.so 2>/dev/null | grep -m3 -E "^2\.[0-9]+\.[0-9]+" | head -n 3
echo "-- python stack"
python3 - <<'PY'
import torch, torch_musa
print("torch", torch.__version__, "| torch_musa", torch_musa.__version__)
print("musa runtime (torch)", getattr(torch.version, "musa", "?"))
PY
echo "-- image"
cat /etc/os-release 2>/dev/null | head -n 2
