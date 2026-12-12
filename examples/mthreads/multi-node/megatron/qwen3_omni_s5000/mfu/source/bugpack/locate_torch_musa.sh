#!/bin/bash
# Locate the torch_musa code path that handles "no device set" in lazy comm init. Read-only.
T=$(python3 -c "import torch_musa, os; print(os.path.dirname(torch_musa.__file__))" 2>/dev/null)
echo "torch_musa=$T"
echo "version: $(python3 -c "import torch_musa; print(getattr(torch_musa,'__version__','?'))" 2>/dev/null)"
echo "=== python files mentioning lazy / Guessing / device_id:"
grep -rln -e "Guessing device" -e "lazy" -e "device_id" "$T" --include=*.py 2>/dev/null | head -n 8
echo "=== the Guessing warning text lives in:"
grep -rn "Guessing device" "$T" 2>/dev/null | head -n 3 | cut -c1-160
grep -c "Guessing device" /usr/local/lib/python3.12/site-packages/torch/lib/libtorch_cuda.so 2>/dev/null | sed 's/^/libtorch_cuda.so hits: /'
for so in "$T"/lib/*.so; do n=$(strings "$so" 2>/dev/null | grep -c "Guessing device"); [ "$n" != 0 ] && echo "$(basename $so): $n"; done
echo "=== ProcessGroupMCCL symbol owners:"
for so in "$T"/lib/*.so /usr/local/lib/python3.12/site-packages/torch/lib/libtorch_cpu.so; do
  n=$(strings "$so" 2>/dev/null | grep -c "ProcessGroupMCCL"); [ "$n" != 0 ] && echo "$(basename $so): $n"
done
echo "=== is there a .cpp / source nearby?"
find / -name "ProcessGroupMCCL.cpp" -not -path "*/proc/*" 2>/dev/null | head -n 3
