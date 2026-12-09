#!/usr/bin/env bash
# Run the two-node RoCE worker test: one container per node, one GPU each, IB mapped.
#   node_rank=0|1 MASTER_ADDR=<node0> TAG=<tag> [PORT=31000] bash run_roce_worker_test.sh
set -euo pipefail
root=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
image=dockerhub.kubekey.local/his-test/training-suite:v2.2.0
: "${node_rank:?}" "${MASTER_ADDR:?}" "${TAG:?}"
PORT="${PORT:-31000}"
out="$root/collect/roce_worker_$TAG"
mkdir -p "$out"
set +e
timeout --signal=INT --kill-after=15s 600 docker run --rm --runtime=mthreads --network=host \
    --shm-size=16g --ulimit memlock=-1 --ulimit nofile=65536 --pids-limit 65536 \
    --device=/dev/infiniband:/dev/infiniband \
    -e MTHREADS_VISIBLE_DEVICES=0 -e MUSA_VISIBLE_DEVICES=0 \
    -e QWEN_P2P_ROCE=1 -e QWEN_P2P_ROCE_MASTER="$MASTER_ADDR" -e QWEN_P2P_ROCE_PORT="$PORT" \
    -e RANK="$((node_rank * 8))" -e LOCAL_RANK=0 -e NODE_RANK="$node_rank" -e MASTER_ADDR="$MASTER_ADDR" \
    -e LOCAL_WORLD_SIZE=8 -e NPROC_PER_NODE=8 \
    -e MCCL_SOCKET_IFNAME=bond0 -e MCCL_IB_HCA="${HCA:-mlx5_4:1}" \
    -e MCCL_IB_GID_INDEX="${GID:-3}" -e MCCL_IB_ROCE_VERSION_NUM=2 -e MCCL_DEBUG=INFO \
    -e OMP_NUM_THREADS=2 \
    -v "$root:/repro" -w /repro/source --entrypoint bash "$image" -c \
    "python3 test_roce_worker.py" > "$out/node$node_rank.log" 2>&1
rc=$?
set -e
echo "node$node_rank tag=$TAG rc=$rc"
grep -a -e "ROCE_WORKER_TEST" -e "QWEN_P2P_ROCE" "$out/node$node_rank.log" | head -n 6 | cut -c1-200
grep -a -e "NET/IB" "$out/node$node_rank.log" | sed 's/^.*Channel/Channel/' | sort -u | head -n 3
grep -a -e "Traceback" -e "Error" -e "error" "$out/node$node_rank.log" | grep -v "Error loading" | head -n 4 | cut -c1-180
