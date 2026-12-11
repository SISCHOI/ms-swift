#!/bin/bash
# NV reference, launcher 1 of 2: torchrun + torch.distributed (mirrors how the MUSA training launches).
# Run on BOTH nodes. Shapes: P8 = 8 procs/node (the shape that crashed on MUSA), P1 = 1 proc/node (control).
#   node_rank=R bash run_nccl_torchrun.sh [P8|P1]
# Refuses to start if any GPU is in use (this box is shared -- never run over someone's job).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
# torchrun may live in the user's ~/.local/bin (232 has torch 2.8 installed there), which a non-login
# `setsid nohup` shell does not have on PATH -- add the usual locations explicitly.
export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"
command -v torchrun >/dev/null || { echo "ABORT: torchrun not found on PATH"; exit 5; }
NPROC=8; [ "${1:-P8}" = P1 ] && NPROC=1
TAG="torchrun_p${NPROC}_$(date +%H%M%S)"
busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>1000{c++} END{print c+0}')
if [ "$busy" -gt 0 ]; then echo "REFUSED: $busy GPU(s) in use on $(hostname) -- wait until idle"; exit 3; fi
echo "node_rank=${node_rank:?} nproc=$NPROC host=$(hostname) tag=$TAG"
mkdir -p /tmp/nv_ref
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET \
NCCL_IB_HCA="${IB_HCA:-mlx5_0,mlx5_1,mlx5_2,mlx5_5,mlx5_6,mlx5_7}" \
NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}" \
${NCCL_SOCKET_IFNAME:+NCCL_SOCKET_IFNAME="$NCCL_SOCKET_IFNAME"} \
torchrun --nnodes 2 --node_rank "$node_rank" --nproc_per_node "$NPROC" \
  --master_addr "${MASTER_ADDR:?}" --master_port "${PORT:-29851}" "$HERE/probe_nccl16.py" \
  2>&1 | stdbuf -oL tee "/tmp/nv_ref/$TAG.n$node_rank.log" | grep -a -E 'PROBE_RESULT|NET/IB|NET/Socket|Using network|Error|error' | head -n 20
echo "rc=${PIPESTATUS[0]} log=/tmp/nv_ref/$TAG.n$node_rank.log"
