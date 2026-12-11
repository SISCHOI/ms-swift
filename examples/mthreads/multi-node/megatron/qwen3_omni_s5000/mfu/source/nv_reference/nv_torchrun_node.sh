#!/bin/bash
# Two-node torchrun on H200 with a consistent NCCL on both sides.
#   231: system /usr/local/lib/libnccl.so.2 = 2.28.9 (torch's bundled copy dir is empty) -> use as is.
#   232: torch bundles 2.27.3 -> prepend a user-dir copy of 2.28.9 via LD_LIBRARY_PATH (no system change).
#   NODE_RANK=0|1 PORT=... SHAPE=P8|P1 bash nv_torchrun_node.sh
set -u
export PATH=/home/mccxadmin/.local/bin:/usr/local/bin:$PATH
# torch links libnccl through its own rpath, so LD_LIBRARY_PATH is ignored; LD_PRELOAD wins. 2.28.9
# exports every symbol torch references (ncclMemFree etc.), unlike the older 2.18 copy.
if [ -f /home/mccxadmin/nccl_2289/libnccl.so.2 ]; then
  export LD_PRELOAD=/home/mccxadmin/nccl_2289/libnccl.so.2${LD_PRELOAD:+:$LD_PRELOAD}
  echo "nccl_pin=/home/mccxadmin/nccl_2289/libnccl.so.2 (2.28.9)"
else
  echo "nccl_pin=system default"
fi
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET
export NCCL_SOCKET_IFNAME=bond0
export NCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_2,mlx5_5,mlx5_6,mlx5_7
NPROC=8; [ "${SHAPE:-P8}" = P8 ] || NPROC=1
[ "$NPROC" = 1 ] && export CUDA_VISIBLE_DEVICES=0
cd /home/mccxadmin/nv_ref
exec torchrun --nnodes 2 --node_rank "${NODE_RANK:?}" --nproc_per_node "$NPROC" \
  --master_addr 10.10.142.231 --master_port "${PORT:-29903}" probe_nccl16.py
