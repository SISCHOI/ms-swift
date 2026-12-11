#!/bin/bash
# Layer B node script, MUSA container (mccl). No torchrun.
#   RANK=0|1 ORDER=p2p_first|ar_first bash layerB_musa.sh
set -u
export BACKEND=mccl ORDER="${ORDER:?}" RANK="${RANK:?}" WORLD_SIZE=2
export MASTER_ADDR=10.121.32.16 MASTER_PORT=29971
export MCCL_SOCKET_IFNAME=bond0 MCCL_IB_HCA=mlx5_4:1 MCCL_IB_GID_INDEX=3 MCCL_IB_ROCE_VERSION_NUM=2 MCCL_DEBUG=WARN
cd /mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/three_issues/common_root
exec python3 probe_layerB.py
