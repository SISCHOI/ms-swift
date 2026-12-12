#!/bin/bash
# Capture MCCL's own INFO log for both ranks in a given POLICY, extract the comm-establishment trace.
# Usage: POLICY=none|set_rank bash mccl_trace.sh
set -u
cd /repro/three_issues/bugpack
export MCCL_SOCKET_IFNAME=bond0 MCCL_IB_HCA=mlx5_4:1 MCCL_IB_GID_INDEX=3 MCCL_IB_ROCE_VERSION_NUM=2
export MCCL_DEBUG=INFO MCCL_DEBUG_SUBSYS=INIT,NET,GRAPH RANK=$1 POLICY=${POLICY:-none} SETDEV=1 WORLD_SIZE=2
export MASTER_ADDR=10.121.32.16 MASTER_PORT=${MASTER_PORT:-29811}
timeout 70 python3 matrix_device_policy.py > /tmp/mccl_$1.log 2>&1
echo "rc=$?"
# The lines that matter: which transport each comm picked, and any WARN/ERROR
grep -a -n -e "Init COMPLETE" -e "Init START" -e "comm 0x" -e "NET/IB : Using" -e "NET/IB: Using" -e "Using network" -e "via NET" -e "NET/Socket" -e "Channel" -e "MCCL WARN" -e "MCCL ERROR" -e "Could not" -e "failed" /tmp/mccl_$1.log \
  | sed 's/^\([0-9]*\):.*\(MCCL\)/\1: \2/' | cut -c1-200 | head -n 40
echo "--- step lines:"; grep -a -e "POLICY=" -e "after p2p" -e "after allreduce" -e "DONE" /tmp/mccl_$1.log | cut -c1-120
