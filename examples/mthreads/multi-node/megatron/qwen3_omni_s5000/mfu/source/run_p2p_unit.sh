#!/usr/bin/env bash
# Driver for test_p2p_unit.py: one container per node, production container arguments.
#
#   node_rank=0|1 TAG=<tag> MODE=mccl_p2p|tcp_p2p|mccl_coll NPROC=1|8 [RDMA=0|1] \
#     [SIZES=1,8,32] [PEER=<rank>] [TIMEOUT=300] [PORT=29890] bash run_p2p_unit.sh
#
# Writes <root>/collect/p2p_unit_<TAG>/node<rank>.log and prints the P2P_UNIT_RESULT line plus the
# MCCL transport it picked (MCCL_DEBUG=INFO). A bash `timeout` wraps the container: no RESULT line
# means the path stalled or crashed, and the exit code says which.
set -euo pipefail
root=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
image=dockerhub.kubekey.local/his-test/training-suite:v2.2.0
: "${node_rank:?}" "${TAG:?}" "${MODE:?}" "${MASTER_ADDR:?}"
NPROC="${NPROC:-1}"
PORT="${PORT:-29890}"
TIMEOUT="${TIMEOUT:-300}"
SIZES="${SIZES:-1,8,32}"
out="$root/collect/p2p_unit_$TAG"
mkdir -p "$out"
# RDMA=1 maps the RDMA devices and pins RoCE (GID 3); RDMA=0 forces Socket with MCCL_IB_DISABLE=1;
# RDMA=prod is what the training container does: no device mapping and no MCCL_IB_* at all, so MCCL
# falls back on its own. The three are different code paths inside MCCL, which is why all three are
# measured rather than assuming they behave alike.
transport=()
case "${RDMA:-0}" in
    1) transport=(--device=/dev/infiniband:/dev/infiniband -e MCCL_IB_HCA="${MCCL_IB_HCA:-mlx5_4:1}"
                  -e MCCL_IB_GID_INDEX=3 -e MCCL_IB_ROCE_VERSION_NUM=2) ;;
    0) transport=(-e MCCL_IB_DISABLE=1) ;;
    prod) transport=() ;;
    *) echo "RDMA must be 0, 1 or prod" >&2; exit 2 ;;
esac
devs=$(seq -s, 0 "$((NPROC - 1))")
set +e
timeout --signal=INT --kill-after=15s "$TIMEOUT" docker run --rm --runtime=mthreads --network=host \
    ${IPC_HOST:+--ipc=host} \
    --shm-size=16g --ulimit memlock=-1 --ulimit nofile=65536 --pids-limit 65536 \
    -e MTHREADS_VISIBLE_DEVICES="$devs" -e MUSA_VISIBLE_DEVICES="$devs" \
    -e NPROC_PER_NODE="$NPROC" -e NODE_RANK="$node_rank" \
    -e MASTER_ADDR="$MASTER_ADDR" -e MASTER_PORT="$PORT" \
    -e MCCL_SOCKET_IFNAME=bond0 -e NCCL_SOCKET_IFNAME=bond0 \
    -e OMP_NUM_THREADS=2 -e QWEN_RANKS_PER_NODE="$NPROC" \
    ${MCCLDBG:+-e MCCL_DEBUG=INFO -e MCCL_DEBUG_SUBSYS=INIT,NET} \
    -e P2P_UNIT_MODE="$MODE" -e P2P_UNIT_SIZES="$SIZES" -e P2P_UNIT_PEER="${PEER:-}" \
    "${transport[@]}" -v "$root:/repro" -w /repro --entrypoint bash "$image" -c \
    "stdbuf -oL -eL torchrun --nnodes 2 --node_rank $node_rank --nproc_per_node $NPROC \
        --master_addr $MASTER_ADDR --master_port $PORT source/test_p2p_unit.py" \
    > "$out/node$node_rank.log" 2>&1
rc=$?
set -e
echo "node$node_rank tag=$TAG mode=$MODE rdma=${RDMA:-0} nproc=$NPROC rc=$rc"
grep -a P2P_UNIT_RESULT "$out/node$node_rank.log" | cut -c1-900 || true
grep -a -i -e "NET/IB :" -e "NET/Socket" -e "Using network" "$out/node$node_rank.log" \
    | sed 's/^.*MCCL INFO //' | sort -u | head -n 3 || true
grep -a -e "stack smashing" -e "operation aborted" -e "invalid usage" -e "Traceback" -e "Error:" \
    "$out/node$node_rank.log" | grep -v 'Error loading' | head -n 4 | cut -c1-200 || true
