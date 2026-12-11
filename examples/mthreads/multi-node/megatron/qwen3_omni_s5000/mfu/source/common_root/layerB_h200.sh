#!/bin/bash
# Layer B node script, H200 host (nccl). No torchrun.
#   RANK=0|1 ORDER=p2p_first|ar_first bash layerB_h200.sh
set -u
export PATH=/home/mccxadmin/.local/bin:/usr/local/bin:$PATH
export BACKEND=nccl ORDER="${ORDER:?}" RANK="${RANK:?}" WORLD_SIZE=2
export MASTER_ADDR=10.10.142.231 MASTER_PORT=29971
export NCCL_SOCKET_IFNAME=bond0 NCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_2,mlx5_5,mlx5_6,mlx5_7 NCCL_DEBUG=WARN
# 232 bundles nccl 2.27.3, 231 has system 2.28.9; pin 232 to the copied 2.28.9 so the handshake matches
if [ -f /home/mccxadmin/nccl_2289/libnccl.so.2 ]; then
  export LD_PRELOAD=/home/mccxadmin/nccl_2289/libnccl.so.2
  echo "nccl_pin=2.28.9 copy"
else
  echo "nccl_pin=system 2.28.9"
fi
cd /home/mccxadmin/nv_ref
exec python3 probe_layerB.py
