#!/bin/bash
# CUDA counterpart of mccl_trace2.sh: same probe (exp4), same interleaved timeline, NCCL's own log.
# Shows which device each communicator lands on when NOTHING sets the device. Usage: bash ncc_trace2.sh <rank>
set -u
export PATH=/home/mccxadmin/.local/bin:/usr/local/bin:$PATH
cd /home/mccxadmin/nv_ref
export NCCL_SOCKET_IFNAME=bond0 NCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_2,mlx5_5,mlx5_6,mlx5_7
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET
export RANK=$1 WORLD_SIZE=2 MASTER_ADDR=10.10.142.231 MASTER_PORT=${MASTER_PORT:-29831}
if [ -f /home/mccxadmin/nccl_2289/libnccl.so.2 ]; then export LD_PRELOAD=/home/mccxadmin/nccl_2289/libnccl.so.2; fi
timeout 60 python3 exp4_current_device_cuda.py > /tmp/ncc2_$1.log 2>&1
echo "rc=$?"
grep -a -n -e "CURDEV" -e "Init COMPLETE" -e "using GPU" -e "Guessing" -e "NCCL WARN" /tmp/ncc2_$1.log \
  | sed -e 's/^\([0-9]*\):.*\(CURDEV\)/\1: \2/' -e 's/^\([0-9]*\):.*\(NCCL INFO comm\|NCCL WARN\|\[rank[0-9]*\]:\[W\)/\1: \2/' | cut -c1-170 | head -n 40
