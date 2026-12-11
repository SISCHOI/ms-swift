#!/bin/bash
# Layer C node script, H200: C API only.
#   RANK=0|1 bash layerC_h200.sh
set -u
export PATH=/home/mccxadmin/.local/bin:/usr/local/bin:$PATH
export BACKEND=nccl RANK="${RANK:?}" WORLD_SIZE=2 MASTER_ADDR=10.10.142.231 MASTER_PORT=29981
export NCCL_SOCKET_IFNAME=bond0 NCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_2,mlx5_5,mlx5_6,mlx5_7 NCCL_DEBUG=WARN
if [ -f /home/mccxadmin/nccl_2289/libnccl.so.2 ]; then export LD_PRELOAD=/home/mccxadmin/nccl_2289/libnccl.so.2; fi
cd /home/mccxadmin/nv_ref
exec python3 probe_layerC.py
