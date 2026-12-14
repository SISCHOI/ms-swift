#!/bin/bash
# Issue 1a on worker3503x: plain torch.distributed (no torchrun), one process per host, nothing sets
# the device. Two cells: SETDEV=0 (expected to hang) and SETDEV=1 (expected to pass).
#   RANK=0|1 SETDEV=0|1 PORT=... bash run_1a_w35.sh    -> prints the last probe lines + verdict
set -u
NR=${RANK:?}; SD=${SETDEV:-0}; PORT=${PORT:-29881}
IMG=$(docker images --format '{{.Repository}}:{{.Tag}}' | grep 'musa4.3.10-torch2.9.0.post1' | grep -v -E 'joybuilder|<none>' | head -n1)
HCA=$(for d in /sys/class/infiniband/mlx5_*; do [ "$(cat $d/ports/1/rate 2>/dev/null | awk '{print $1}')" = 400 ] && basename $d && break; done)
docker rm -f mccl_1a >/dev/null 2>&1
docker run -d --name mccl_1a --network=host --ipc=host --ulimit memlock=-1 --device=/dev/infiniband \
  -e MTHREADS_VISIBLE_DEVICES=0,1 -e RANK=$NR -e WORLD_SIZE=2 -e SETDEV=$SD -e BACKEND=mccl \
  -e MASTER_ADDR=10.20.35.30 -e MASTER_PORT=$PORT \
  -e MCCL_SOCKET_IFNAME=bond0 -e MCCL_IB_HCA=$HCA -e MCCL_IB_GID_INDEX=3 -e MCCL_IB_ROCE_VERSION_NUM=2 \
  -e MCCL_DEBUG=WARN -v /tmp:/tmp --entrypoint python3 "$IMG" /tmp/repro_minimal.py >/dev/null
echo "started rank=$NR setdev=$SD port=$PORT hca=$HCA container=mccl_1a"
