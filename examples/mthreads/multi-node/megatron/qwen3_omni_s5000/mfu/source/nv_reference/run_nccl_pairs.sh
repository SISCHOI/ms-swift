#!/bin/bash
# NV reference: same-index GPU pair groups vs one big group, at the pipeline tensor size (32 MiB).
# Mirrors the MUSA finding (2-rank pairs 36 GB/s vs 16-rank group 22 GB/s at 32 MiB).
#   bash run_nccl_pairs.sh            # 8 concurrent 2-rank pairs (GPU i <-> GPU i), then one 16-rank group
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>1000{c++} END{print c+0}')
if [ "$busy" -gt 0 ]; then echo "REFUSED: $busy GPU(s) in use on $(hostname) -- wait until idle"; exit 3; fi
SRC="${NCCL_TESTS_DIR:-$HERE/nccl-tests}"; BIN="$SRC/build/sendrecv_perf"
[ -x "$BIN" ] || { echo "run run_nccl_tests.sh first (builds nccl-tests)"; exit 4; }
TAG="pairs_$(date +%H%M%S)"; mkdir -p /tmp/nv_ref; OUT="/tmp/nv_ref/$TAG.log"; : > "$OUT"
echo "=== A: eight concurrent 2-rank pairs (GPU i <-> GPU i), 32 MiB" | tee -a "$OUT"
for i in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$i NCCL_DEBUG=INFO mpirun --allow-run-as-root -host "${N0:?}:1,${N1:?}:1" -np 2 \
    --map-by ppr:1:node --mca btl_tcp_if_include "${BOOT_NIC:-bond0}" \
    "$BIN" -b 32M -e 32M -f 2 -g 1 >> "/tmp/nv_ref/$TAG.pair$i.log" 2>&1 &
done; wait
for i in 0 1 2 3 4 5 6 7; do
  printf "  pair%s: %s\n" "$i" "$(grep -a -E '^ *33554432 ' "/tmp/nv_ref/$TAG.pair$i.log" | tail -n1 | awk '{print $6" us, "$7" GB/s"}')"
done | tee -a "$OUT"
echo "=== B: one 16-rank group (rank i <-> i+8), 32 MiB" | tee -a "$OUT"
NCCL_DEBUG=INFO mpirun --allow-run-as-root -host "${N0:?}:8,${N1:?}:8" -np 16 --map-by ppr:8:node \
  --mca btl_tcp_if_include "${BOOT_NIC:-bond0}" "$BIN" -b 32M -e 32M -f 2 -g 1 > "/tmp/nv_ref/$TAG.group16.log" 2>&1
grep -a -E '^ *33554432 ' "/tmp/nv_ref/$TAG.group16.log" | tail -n1 | awk '{print "  group16: "$6" us, "$7" GB/s"}' | tee -a "$OUT"
echo "transport: $(grep -a -o -E 'via NET/(IB|Socket)[^ ]*' "/tmp/nv_ref/$TAG.group16.log" | sort | uniq -c | tr '\n' ' ')" | tee -a "$OUT"
echo "log=$OUT"
