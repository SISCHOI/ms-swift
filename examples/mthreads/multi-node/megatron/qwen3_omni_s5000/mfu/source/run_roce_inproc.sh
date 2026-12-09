#!/usr/bin/env bash
# Driver for test_roce_pairs_inproc.py: one container per node, RDMA mapped, no worker subprocess.
#
#   node_rank=0|1 TAG=<tag> MASTER_ADDR=<node0> [NPROC=8] [SIZES=32,64] [PORT=29930] \
#     [HCA=mlx5_4:1] [GID=3] bash run_roce_inproc.sh
#
# The script itself sets MCCL_IB_DISABLE=1 around the 16-rank init and drops it before creating the
# eight two-rank groups, so this container only has to provide the devices and the RoCE env.
set -euo pipefail
root=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
image=dockerhub.kubekey.local/his-test/training-suite:v2.2.0
: "${node_rank:?}" "${TAG:?}" "${MASTER_ADDR:?}"
NPROC="${NPROC:-8}"
PORT="${PORT:-29930}"
SIZES="${SIZES:-32,64}"
HCA="${HCA:-mlx5_4:1}"
GID="${GID:-3}"
out="$root/collect/roce_inproc_$TAG"
mkdir -p "$out"
devs=$(seq -s, 0 "$((NPROC - 1))")
set +e
timeout --signal=INT --kill-after=15s 400 docker run --rm --runtime=mthreads --network=host \
    --shm-size=16g --ulimit memlock=-1 --ulimit nofile=65536 --pids-limit 65536 \
    --device=/dev/infiniband:/dev/infiniband \
    -e MTHREADS_VISIBLE_DEVICES="$devs" -e MUSA_VISIBLE_DEVICES="$devs" \
    -e NPROC_PER_NODE="$NPROC" -e NODE_RANK="$node_rank" -e QWEN_RANKS_PER_NODE="$NPROC" \
    -e MASTER_ADDR="$MASTER_ADDR" -e MASTER_PORT="$PORT" \
    -e MCCL_SOCKET_IFNAME=bond0 -e NCCL_SOCKET_IFNAME=bond0 \
    -e MCCL_IB_HCA="$HCA" -e MCCL_IB_GID_INDEX="$GID" -e MCCL_IB_ROCE_VERSION_NUM=2 \
    -e MCCL_DEBUG=INFO -e MCCL_DEBUG_SUBSYS=INIT,NET \
    -e OMP_NUM_THREADS=2 -e P2P_UNIT_SIZES="$SIZES" \
    -v "$root:/repro" -w /repro --entrypoint bash "$image" -c \
    "stdbuf -oL -eL torchrun --nnodes 2 --node_rank $node_rank --nproc_per_node $NPROC \
        --master_addr $MASTER_ADDR --master_port $PORT source/test_roce_pairs_inproc.py" \
    > "$out/node$node_rank.log" 2>&1
rc=$?
set -e
echo "node$node_rank tag=$TAG rc=$rc"
grep -a "ROCE_INPROC_RESULT" "$out/node$node_rank.log" | head -n 3 | cut -c1-800 || true
echo "--- transports MCCL actually chose, per communicator"
grep -a -e "NET/IB" -e "NET/Socket" "$out/node$node_rank.log" \
    | sed 's/^.*Channel/Channel/' | sort -u | head -n 6 || true
grep -a -e "stack smashing" -e "unhandled" -e "Traceback" -e "Error:" \
    "$out/node$node_rank.log" | grep -v 'Error loading' | head -n 5 | cut -c1-200 || true
