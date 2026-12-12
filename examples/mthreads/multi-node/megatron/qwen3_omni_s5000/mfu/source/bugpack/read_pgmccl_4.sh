#!/bin/bash
F=/usr/local/lib/python3.12/site-packages/torch_musa/csrc/distributed/ProcessGroupMCCL.cpp
L=$(grep -n "ProcessGroupMCCL::pointToPoint(" "$F" | head -n1 | cut -d: -f1)
echo "########## pointToPoint (from L$L)"
sed -n "${L},$((L+75))p" "$F"
echo "########## allreduce body: which key"
L3=$(grep -n "ProcessGroupMCCL::allreduce(" "$F" | head -n1 | cut -d: -f1)
sed -n "$((L3+30)),$((L3+62))p" "$F"
echo "########## Collective() key derivation"
L4=$(grep -n "ProcessGroupMCCL::Collective(" "$F" | head -n1 | cut -d: -f1)
sed -n "${L4},$((L4+50))p" "$F" | grep -n -e "key" -e "device" -e "getDeviceKey" -e "initMCCLComm" -e "usedDevice" | head -n 16
