#!/bin/bash
# Cross-machine node script (CUDA/NCCL, H200). No torchrun. Mirrors repro_xnode_musa.sh.
#   RANK=0|1 ORDER=p2p_first|ar_first [SETDEV=1] bash repro_xnode_h200.sh
set -u
export PATH=/home/mccxadmin/.local/bin:/usr/local/bin:$PATH
export BACKEND=nccl ORDER="${ORDER:?}" RANK="${RANK:?}" WORLD_SIZE=2 EAGER="${EAGER:-0}" TIMEOUT_S="${TIMEOUT_S:-60}"
export MODE="${MODE:-with_barrier}" PRE_CUR="${PRE_CUR:-0}" DEV_OBJ="${DEV_OBJ:-0}" TIMEOUT="${TIMEOUT:-40}" STEP="${STEP:-0}" MASTER_ADDR=10.10.142.231 MASTER_PORT="${MASTER_PORT:-29721}" SETDEV="${SETDEV:-0}"
export NCCL_SOCKET_IFNAME=bond0 NCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_2,mlx5_5,mlx5_6,mlx5_7 NCCL_DEBUG=WARN
if [ -f /home/mccxadmin/nccl_2289/libnccl.so.2 ]; then export LD_PRELOAD=/home/mccxadmin/nccl_2289/libnccl.so.2; fi
cd /home/mccxadmin/nv_ref
exec python3 "${PROBE:-repro_minimal}.py"
