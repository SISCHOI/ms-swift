#!/bin/bash
# MUSA side: how is deviceKey built, where does localDeviceCount_ come from, and how does the
# allreduce path pick its comm after a P2P already created one? Read-only.
F=/usr/local/lib/python3.12/site-packages/torch_musa/csrc/distributed/ProcessGroupMCCL.cpp
echo "########## localDeviceCount_ / usedDeviceIdxs_ definitions"
grep -n -e "localDeviceCount_" -e "usedDeviceIdxs_" "$F" | head -n 16
echo "########## deviceKey construction (getDeviceKey / deviceKey =)"
grep -n -e "deviceKey" "$F" | head -n 24
echo "########## Collective entry: which key does allreduce use to look up the comm?"
grep -n -e "::allreduce(" -e "::_allreduce_base(" -e "getMCCLComm(" "$F" | head -n 8
L=$(grep -n "ProcessGroupMCCL::getMCCLComm(" "$F" | head -n1 | cut -d: -f1)
[ -n "$L" ] && { echo "########## getMCCLComm (from L$L)"; sed -n "${L},$((L+45))p" "$F"; }
echo "########## _isend_irecv / send: how p2pKey is formed"
L2=$(grep -n "ProcessGroupMCCL::send(" "$F" | head -n1 | cut -d: -f1)
[ -n "$L2" ] && sed -n "${L2},$((L2+46))p" "$F"
