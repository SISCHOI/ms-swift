#!/bin/bash
# Cross-machine repro node script (MUSA container). No torchrun.
#   RANK=0|1 ORDER=p2p_first|ar_first [EAGER=1] [USE_IB=1] bash repro_xnode_musa.sh
set -u
export BACKEND=mccl ORDER="${ORDER:?}" RANK="${RANK:?}" WORLD_SIZE=2 EAGER="${EAGER:-0}"
export MASTER_ADDR=10.121.32.16 MASTER_PORT="${MASTER_PORT:-29701}" TIMEOUT_S="${TIMEOUT_S:-60}"
if [ "${USE_IB:-0}" = 1 ]; then
  export MCCL_SOCKET_IFNAME=bond0 MCCL_IB_HCA=mlx5_4:1 MCCL_IB_GID_INDEX=3 MCCL_IB_ROCE_VERSION_NUM=2
else
  # Socket path: still cross-machine, but no RoCE at all. Isolates "cross-machine" from "IB".
  export MCCL_SOCKET_IFNAME=bond0 MCCL_IB_DISABLE=1
fi
export MCCL_DEBUG=WARN DEVS="${DEVS:-0,1}" MODE="${MODE:-with_barrier}" FORCED_DEV="${FORCED_DEV:-0}" POLICY="${POLICY:-none}"
cd /mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/three_issues/bugpack
export SETDEV="${SETDEV:-0}"
export SWITCH="${V:-}"
exec python3 "${PROBE:-repro_minimal}.py"
