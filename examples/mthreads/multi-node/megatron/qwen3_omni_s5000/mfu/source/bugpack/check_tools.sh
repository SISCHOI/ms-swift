#!/bin/bash
# Tools for observing the TCPStore protocol directly (the keys are sent in cleartext).
for t in strace tcpdump ss ltrace lldb objdump readelf nm; do printf "%-9s %s\n" "$t:" "$(command -v $t 2>/dev/null || echo MISSING)"; done
echo "=== can we apt (offline check)?"; timeout 8 apt-get -s install gdb 2>&1 | tail -n 2
echo "=== torch_musa .so location:"
python3 - <<'PY'
import torch_musa, os, subprocess
d = os.path.dirname(torch_musa.__file__); print("pkg:", d)
out = subprocess.run(["bash","-c",f"find {d} -name '*.so*' | head -n 20"],capture_output=True,text=True).stdout
print(out or "(none in package)")
out = subprocess.run(["bash","-c","grep -l 'is setting up MCCL communicator' /usr/local/lib/python3.12/site-packages/torch/lib/*.so 2>/dev/null"],capture_output=True,text=True).stdout
print("in torch/lib:", out or "(none)")
PY
