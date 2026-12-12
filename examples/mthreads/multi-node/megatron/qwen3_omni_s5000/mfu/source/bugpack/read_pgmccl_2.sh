#!/bin/bash
# Read the three relevant regions of ProcessGroupMCCL.cpp in full.
F=/usr/local/lib/python3.12/site-packages/torch_musa/csrc/distributed/ProcessGroupMCCL.cpp
echo "########## guessDeviceId (L3932-3999)"
sed -n '3932,3999p' "$F"
echo "########## broadcastUniqueMCCLID (L1978-2080)"
sed -n '1978,2080p' "$F"
echo "########## the lazy single-P2P-op call site (L2140-2175)"
sed -n '2140,2175p' "$F"
