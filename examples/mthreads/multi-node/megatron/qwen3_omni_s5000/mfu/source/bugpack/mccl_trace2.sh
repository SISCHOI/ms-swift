#!/bin/bash
# Re-read the MCCL trace WITHOUT assuming which comm is which. Print, in order, every comm
# "Init COMPLETE" with its busId AND the torch-side step markers interleaved, plus every
# "Channel 00 :" line (shows which busId each rank thinks it and its peer are on).
set -u
cd /repro/three_issues/bugpack
export MCCL_SOCKET_IFNAME=bond0 MCCL_IB_HCA=mlx5_4:1 MCCL_IB_GID_INDEX=3 MCCL_IB_ROCE_VERSION_NUM=2
export MCCL_DEBUG=INFO MCCL_DEBUG_SUBSYS=INIT,NET,GRAPH RANK=$1 POLICY=${POLICY:-none} SETDEV=0 WORLD_SIZE=2
export MASTER_ADDR=10.121.32.16 MASTER_PORT=${MASTER_PORT:-29821}
timeout 70 python3 exp4_current_device.py > /tmp/mccl2_$1.log 2>&1
echo "rc=$?"
# interleaved timeline: step markers, comm creation, channel 00 of each direction
grep -a -n -e "CURDEV" -e "Init COMPLETE" -e "Channel 00 :" -e "Channel 01/04" -e "MCCL WARN" -e "mccl:send" -e "mccl:recv" -e "mccl:all_reduce" /tmp/mccl2_$1.log \
  | sed -e 's/^\([0-9]*\):.*\(CURDEV\)/\1: \2/' -e 's/^\([0-9]*\):.*\(MCCL INFO comm \|MCCL INFO Channel\|MCCL WARN\)/\1: \2/' | cut -c1-170 | head -n 60
