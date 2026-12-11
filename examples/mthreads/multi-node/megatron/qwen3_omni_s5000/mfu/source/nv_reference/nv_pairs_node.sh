#!/bin/bash
# torchrun P8 (8/node) running probe_nccl_pairs.py on the H200 pair. Same env discipline as before.
set -u
export PATH=/home/mccxadmin/.local/bin:/usr/local/bin:$PATH
if [ -f /home/mccxadmin/nccl_2289/libnccl.so.2 ]; then
  export LD_PRELOAD=/home/mccxadmin/nccl_2289/libnccl.so.2${LD_PRELOAD:+:$LD_PRELOAD}
  echo "nccl_pin=/home/mccxadmin/nccl_2289/libnccl.so.2 (2.28.9)"
else
  echo "nccl_pin=system default"
fi
export NCCL_DEBUG=INFO NCCL_SOCKET_IFNAME=bond0
export NCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_2,mlx5_5,mlx5_6,mlx5_7
cd /home/mccxadmin/nv_ref
exec torchrun --nnodes 2 --node_rank "${NODE_RANK:?}" --nproc_per_node 8 \
  --master_addr 10.10.142.231 --master_port "${PORT:-29931}" probe_nccl_pairs.py
