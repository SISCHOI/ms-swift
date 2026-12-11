#!/bin/bash
# nccl-tests on the H200 pair, same tool as the MUSA side (sendrecv_perf), with the MPI launcher fixed:
#   - plm=ssh explicit, no LD_PRELOAD (nccl-tests links /usr/local/lib/libnccl.so.2 = 2.28.9 on both hosts;
#     232 got a copy under ~/nccl_2289 which we add via LD_LIBRARY_PATH only for the binary, not torch)
#   - A: one 16-rank group (8/node)   B: eight 2-rank pairs (GPU i <-> i)   at 32 MiB and a small sweep
# Run on node0 (231). Each mpirun under `timeout -k` so children cannot escape.
set -u
export PATH=/home/mccxadmin/.local/bin:/usr/local/bin:$PATH
N0=10.10.142.231; N1=10.10.142.232
SRC=/home/mccxadmin/nv_ref/nccl-tests; BIN="$SRC/build/sendrecv_perf"
[ -x "$BIN" ] || { echo "sendrecv_perf missing"; exit 4; }
LOGDIR=/tmp/nv_pairs; mkdir -p "$LOGDIR"
COMMON=(-x NCCL_DEBUG=INFO -x NCCL_SOCKET_IFNAME=bond0
        -x NCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_2,mlx5_5,mlx5_6,mlx5_7 -x PATH
        -x LD_LIBRARY_PATH=/home/mccxadmin/nccl_2289:/usr/local/lib)

run() {  # $1 tag, rest = mpirun args
  local tag="$1"; shift
  timeout -k 5 150 mpirun --allow-run-as-root --mca plm=ssh --mca plm_rsh_args="-o StrictHostKeyChecking=no" \
    --mca btl_tcp_if_include bond0 "${COMMON[@]}" "$@" > "$LOGDIR/$tag.log" 2>&1
  local rc=$?
  pkill -9 -f "sendrecv_perf" 2>/dev/null
  local row=$(grep -a -E '^ *33554432 ' "$LOGDIR/$tag.log" | tail -n1 | awk '{print $6" us, "$7" GB/s"}')
  local ver=$(grep -a -o -E 'NCCL version [0-9.]+' "$LOGDIR/$tag.log" | sort -u | tr '\n' ' ')
  local net=$(grep -a -o -E 'via NET/[A-Za-z]+(/[0-9]+)?(/[A-Za-z]+)?' "$LOGDIR/$tag.log" | sort | uniq -c | sort -rn | head -n 2 | awk '{printf "%s x%s ", $2, $1}')
  printf "%-14s rc=%-3s %s | %s | %s\n" "$tag" "$rc" "${row:-NO_DATA}" "${ver:-?}" "${net:-?}"
}

echo "== B: eight 2-rank pairs (GPU i <-> i), 8M..512M sweep"
for i in 0 1 2 3 4 5 6 7; do
  timeout -k 5 150 mpirun --allow-run-as-root --mca plm=ssh --mca plm_rsh_args="-o StrictHostKeyChecking=no" \
    --mca btl_tcp_if_include bond0 "${COMMON[@]}" -x CUDA_VISIBLE_DEVICES=$i \
    --host "$N0:1,$N1:1" -np 2 --map-by ppr:1:node --oversubscribe \
    "$BIN" -b 8M -e 512M -f 2 -g 1 > "$LOGDIR/B_pair$i.log" 2>&1 &
done; wait
pkill -9 -f sendrecv_perf 2>/dev/null
for i in 0 1 2 3 4 5 6 7; do
  a=$(grep -a -E '^ *33554432 ' "$LOGDIR/B_pair$i.log" | tail -n1 | awk '{print $6" us, "$7" GB/s"}')
  b=$(grep -a -E '^ *536870912 ' "$LOGDIR/B_pair$i.log" | tail -n1 | awk '{print $6" us, "$7" GB/s"}')
  echo "  pair$i: 32MiB=[$a] 512MiB=[$b]"
done
echo "  ver: $(grep -a -o -E 'NCCL version [0-9.]+' "$LOGDIR/B_pair0.log" | sort -u | tr '\n' ' ')"

echo "== A: one 16-rank group (rank i <-> i+8), 8M..512M sweep"
run A_group16 --host "$N0:8,$N1:8" -np 16 --map-by ppr:8:node --oversubscribe \
    "$BIN" -b 8M -e 512M -f 2 -g 1
grep -a -E '^ +(8388608|33554432|536870912) ' "$LOGDIR/A_group16.log" | awk '{printf "  %s: %s us, %s GB/s\n", $1, $6, $7}'
echo "logs: $LOGDIR"
