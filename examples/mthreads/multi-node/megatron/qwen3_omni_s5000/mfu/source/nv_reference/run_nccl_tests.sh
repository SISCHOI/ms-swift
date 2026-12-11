#!/bin/bash
# NV reference, launcher 2 of 2: mpirun + nccl-tests (mirrors the official mccl-test path on MUSA).
# Needs nccl-tests built with MPI=1. If ./build/all_reduce_perf is missing, builds it (make MPI=1).
#   bash run_nccl_tests.sh [all_reduce|sendrecv] [P8|P1]
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
PROG="${1:-all_reduce}"; NPROC=8; [ "${2:-P8}" = P1 ] && NPROC=1
busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>1000{c++} END{print c+0}')
if [ "$busy" -gt 0 ]; then echo "REFUSED: $busy GPU(s) in use on $(hostname) -- wait until idle"; exit 3; fi
SRC="${NCCL_TESTS_DIR:-$HERE/nccl-tests}"
if [ ! -x "$SRC/build/all_reduce_perf" ] || [ ! -x "$SRC/build/sendrecv_perf" ]; then
  echo "building nccl-tests with MPI=1 in $SRC"
  git clone --depth 1 https://github.com/NVIDIA/nccl-tests.git "$SRC" 2>/dev/null || true
  ( cd "$SRC" && make -j"$(nproc)" MPI=1 MPI_HOME=/usr/local/openmpi CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" ) || { echo "build failed"; exit 4; }
fi
case "$PROG" in
  all_reduce) BIN=all_reduce_perf; ARGS="-b 8M -e 512M -f 2 -g 1";;
  sendrecv)   BIN=sendrecv_perf;   ARGS="-b 8M -e 512M -f 2 -g 1";;
  *) echo "unknown prog $PROG"; exit 2;;
esac
TAG="mpirun_${PROG}_p${NPROC}_$(date +%H%M%S)"; mkdir -p /tmp/nv_ref
echo "host=$(hostname) nproc=$NPROC prog=$BIN tag=$TAG"
# one rank per GPU: -g 1 with np = NPROC*2, CUDA_VISIBLE_DEVICES enumerates per rank
mpirun --allow-run-as-root -host "${N0:?}:$NPROC,${N1:?}:$NPROC" -np $((NPROC*2)) --map-by ppr:$NPROC:node \
  --mca btl_tcp_if_include "${BOOT_NIC:-bond0}" \
  -x NCCL_DEBUG=INFO -x NCCL_DEBUG_SUBSYS=INIT,NET \
  "$SRC/build/$BIN" $ARGS 2>&1 | stdbuf -oL tee "/tmp/nv_ref/$TAG.log" | \
  grep -a -E '^ +[0-9]+ +[0-9]+ +float|NET/IB|NET/Socket|Using network|Avg bus|error|Error' | head -n 24
echo "log=/tmp/nv_ref/$TAG.log"
