#!/bin/bash
# Compare the upstream CUDA implementation of the same functions. Read-only.
F=$(ls /usr/local/lib/python3.10/dist-packages/torch/include/torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp 2>/dev/null)
echo "hpp: $F"
S=$(find / -name "ProcessGroupNCCL.cpp" -not -path "*/proc/*" 2>/dev/null | head -n 1); echo "cpp: ${S:-none}"
echo "=== strings in libtorch_cuda.so (the compiled logic we can see):"
strings /usr/local/lib/python3.10/dist-packages/torch/lib/libtorch_cuda.so 2>/dev/null | grep -n -e "broadcast unique ID through store took" -e "Guessing device ID" -e "is setting up NCCL communicator" | head -n 5
echo "=== source lines if present:"
[ -n "$S" ] && { grep -n -e "guessDeviceId" -e "broadcastUniqueNCCLID" -e "mcclCommCounter_\|ncclCommCounter_" "$S" | head -n 12; }
echo "=== torch build:"; python3 -c "import torch; print(torch.__version__, torch.version.git_version[:12])"
