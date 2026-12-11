#!/bin/bash
# Layer A node script for the H200 pair (CUDA/nccl). Run from home dir, no container.
#   NODE_RANK=0|1 ORDER=p2p_first|ar_first NPROC=1|8 MASTER_PORT=... bash layerA_node_h200.sh
set -u
export PATH=/home/mccxadmin/.local/bin:/usr/local/bin:$PATH
if [ -f /home/mccxadmin/nccl_2289/libnccl.so.2 ]; then
  export LD_PRELOAD=/home/mccxadmin/nccl_2289/libnccl.so.2${LD_PRELOAD:+:$LD_PRELOAD}
fi
export BACKEND=nccl ORDER="${ORDER:?}" NCCL_SOCKET_IFNAME=bond0
export NCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_2,mlx5_5,mlx5_6,mlx5_7 NCCL_DEBUG=WARN
cd /home/mccxadmin/nv_ref
exec torchrun --nnodes 2 --node_rank "${NODE_RANK:?}" --nproc_per_node "${NPROC:-1}" \
  --master_addr 10.10.142.231 --master_port "${MASTER_PORT:-29991}" probe_layerA.py
