#!/bin/bash
# Runtime evidence for the store-key divergence: turn on the INFO log that ProcessGroupMCCL.cpp L2160
# already emits around broadcastUniqueMCCLID, plus the Guessing warning. Run on the MUSA pair, failing case.
set -u
cd /repro/three_issues/bugpack
export MCCL_SOCKET_IFNAME=bond0 MCCL_IB_HCA=mlx5_4:1 MCCL_IB_GID_INDEX=3 MCCL_IB_ROCE_VERSION_NUM=2
export MCCL_DEBUG=WARN TORCH_CPP_LOG_LEVEL=INFO RANK=0 SETDEV=0 WORLD_SIZE=2 BACKEND=mccl ORDER=p2p_first
export MASTER_ADDR=10.121.32.16 MASTER_PORT=29791
timeout 150 python3 repro_minimal.py > /tmp/r0.log 2>&1
echo "rc0=$?"
grep -a -n -e "broadcast unique ID" -e "Guessing" -e "using GPU" -e "store->get" -e "\] rank=" -e "took" /tmp/r0.log | sed 's/^\([0-9]*\):.*\(\[W\|broadcast\|using GPU\|store->get\|\] rank=\)/\1: \2/' | head -n 14 | cut -c1-200
