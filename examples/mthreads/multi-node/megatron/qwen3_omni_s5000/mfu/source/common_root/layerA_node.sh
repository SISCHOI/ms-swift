#!/bin/bash
# Layer A on MUSA, run INSIDE the mccl_la container. One variable: ORDER.
#   NODE_RANK=0|1 ORDER=p2p_first|ar_first NPROC=1|8 MASTER_PORT=... bash layerA_node.sh
set -u
export PATH=/usr/local/openmpi/bin:$PATH
export BACKEND=mccl ORDER="${ORDER:?}" MCCL_SOCKET_IFNAME=bond0 MCCL_IB_HCA=mlx5_4:1
export MCCL_IB_GID_INDEX=3 MCCL_IB_ROCE_VERSION_NUM=2 MCCL_DEBUG=WARN
cd /mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/three_issues/common_root
exec torchrun --nnodes 2 --node_rank "${NODE_RANK:?}" --nproc_per_node "${NPROC:-1}" \
  --master_addr 10.121.32.16 --master_port "${MASTER_PORT:-29971}" probe_layerA.py
