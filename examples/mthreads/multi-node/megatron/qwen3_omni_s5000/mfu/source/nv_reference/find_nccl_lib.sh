#!/bin/bash
# Which libnccl actually gets loaded, and what is available? Need 231 and 232 to match.
echo "host=$(hostname)"
echo "--- torch's bundled nccl:"; python3 -c "import torch; print(torch.cuda.nccl.version())" 2>/dev/null
echo "--- libnccl candidates on disk:"
find / -name "libnccl.so*" -not -path "*/proc/*" 2>/dev/null | while read f; do echo "$f -> $(readlink -f "$f")"; done | sort -u | head -n 12
echo "--- ldconfig cache:"; ldconfig -p 2>/dev/null | grep -i libnccl | head -n 5
echo "--- env that could override:"; env | grep -i -e NCCL -e LD_LIBRARY_PATH | head -n 5
echo "--- pip nccl packages:"; pip list 2>/dev/null | grep -i nccl; python3 -m pip list 2>/dev/null | grep -i nccl
