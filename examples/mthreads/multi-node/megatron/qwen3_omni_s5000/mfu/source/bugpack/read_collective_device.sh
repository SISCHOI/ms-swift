#!/bin/bash
F=/usr/local/lib/python3.12/site-packages/torch_musa/csrc/distributed/ProcessGroupMCCL.cpp
echo "########## every place a device is obtained for a collective (not p2p):"
grep -n -e "getDevice(" -e "tensor.device()" -e "tensors\[0\].device()" -e "\.get_device()" -e "current_device()" "$F" | head -n 14
echo "########## allreduce_impl full body:"
L=$(grep -n "::allreduce_impl(" "$F" | head -n1 | cut -d: -f1); echo "at L$L"; sed -n "$((L-2)),$((L+22))p" "$F"
echo "########## the collective( template signature and its first device/key lines:"
grep -n -e "c10::intrusive_ptr<Work> ProcessGroupMCCL::collective(" -e "::collective(" "$F" | head -n 3
L3=$(grep -n "::collective(" "$F" | head -n1 | cut -d: -f1); sed -n "${L3},$((L3+110))p" "$F" | grep -n -e "at::Device device" -e "getDevice" -e "getKeyFromDevice" -e "usedDeviceIdxs_" -e "initMCCLComm" -e "MUSAGuard" -e "gpuGuard" | head -n 12
echo "########## getDevice definition:"
grep -n -B1 -A6 "^at::Device getDevice" "$F" | head -n 12
grep -n -A6 "getDevice(const at::Tensor& tensor)" "$F" | head -n 10
