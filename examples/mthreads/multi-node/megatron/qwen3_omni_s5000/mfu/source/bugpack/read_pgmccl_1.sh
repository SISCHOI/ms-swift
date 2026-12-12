#!/bin/bash
# Read the torch_musa source for the no-device / lazy-init path. Read-only.
F=/usr/local/lib/python3.12/site-packages/torch_musa/csrc/distributed/ProcessGroupMCCL.cpp
echo "lines=$(wc -l < $F)"
echo "=== Guessing / device guessing:"
grep -n -i -e "guess" -e "Guessing" "$F" | head -n 6
echo "=== getLCUDADevice / device resolution helpers:"
grep -n -e "getLCUDADevice" -e "getCurrentCUDAStream" -e "torch::musa::current_device" -e "c10::musa::current_device" -e "MUSAGuard" -e "OptionalMUSAGuard" "$F" | head -n 14
echo "=== broadcastUniqueMCCLID:"
grep -n -e "broadcastUniqueMCCLID" -e "getUniqueMCCLID" -e "mcclGetUniqueId" "$F" | head -n 10
echo "=== lazy / eager / unbatched:"
grep -n -i -e "lazy" -e "eager" -e "unbatched" -e "singleProcess" "$F" | head -n 14
echo "=== send/recv entry points:"
grep -n -e "::send(" -e "::recv(" -e "::isend(" -e "::irecv(" -e "workLoop" "$F" | head -n 10
