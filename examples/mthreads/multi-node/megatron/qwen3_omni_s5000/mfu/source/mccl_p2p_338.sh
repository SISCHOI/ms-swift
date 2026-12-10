#!/bin/bash
# Two-node P2P grouping test on driver 3.3.8 (10.121.33.21 / .23), same shape as the 3.3.10 run:
# A one 16-rank group, B eight concurrent 2-rank groups, C single 2-rank pair, plus a path check.
export PATH=/usr/local/openmpi/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/musa/lib:/usr/local/musa/mudnn/lib:/usr/local/openmpi/lib:${LD_LIBRARY_PATH:-}
MC=/usr/local/musa/mccl_test
LOG=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/collect/mccl_p2p_338
mkdir -p "$LOG"
N0=10.121.33.21; N1=10.121.33.23
IBRV="${IBRV:-}"   # set to 2 if the stack needs the RoCE version pinned (campaign note for 3.3.8)
EXTRA=()
[[ -n "$IBRV" ]] && EXTRA=(-x MCCL_IB_ROCE_VERSION_NUM=$IBRV)
COMMON=(-x MCCL_PROTOS=2 -x MCCL_ALGOS=1 -x MCCL_BUFFSIZE=41943040 -x MCCL_IB_GID_INDEX=3
        -x MCCL_CROSS_NIC=1 -x MUSA_USERQ=1 -x MCCL_NET_SHARED_BUFFERS=0 -x PATH -x LD_LIBRARY_PATH "${EXTRA[@]}")
cat > /root/hostfile_mccl <<EOF
$N0 slots=8
$N1 slots=8
EOF

echo "===== driver inside container"
mthreads-gmi -q 2>/dev/null | grep -m 1 "Driver Version"

echo "===== A: one 16-rank group, sendrecv_perf"
mpirun --allow-run-as-root -hostfile /root/hostfile_mccl -np 16 \
  --mca plm_rsh_args "-p 2222" --mca btl_tcp_if_include bond0 --map-by ppr:8:node \
  "${COMMON[@]}" "$MC/sendrecv_perf" -b 8M -e 512M -f 2 -g 1 > "$LOG/A_sendrecv_16rank.log" 2>&1
grep -a -E "^ *(8388608|33554432|536870912) " "$LOG/A_sendrecv_16rank.log" | tail -n 3
grep -a "Avg bus bandwidth" "$LOG/A_sendrecv_16rank.log" | tail -n 1
grep -a -m 2 -i -e "error" -e "fail" "$LOG/A_sendrecv_16rank.log" | cut -c1-140

echo "===== B: eight concurrent 2-rank groups (GPU i <-> GPU i)"
for i in 0 1 2 3 4 5 6 7; do
  mpirun --allow-run-as-root --host $N0:1,$N1:1 -np 2 \
    --map-by ppr:1:node --oversubscribe \
    --mca plm_rsh_args "-p 2222" --mca btl_tcp_if_include bond0 \
    "${COMMON[@]}" -x MUSA_VISIBLE_DEVICES=$i -x MTHREADS_VISIBLE_DEVICES=$i \
    "$MC/sendrecv_perf" -b 8M -e 512M -f 2 -g 1 > "$LOG/B_pair${i}.log" 2>&1 &
done
wait
for i in 0 1 2 3 4 5 6 7; do
  a=$(grep -a -E '^ *8388608 '  "$LOG/B_pair${i}.log" | tail -n 1 | awk '{print $6" us, "$7" GB/s"}')
  b=$(grep -a -E '^ *33554432 ' "$LOG/B_pair${i}.log" | tail -n 1 | awk '{print $6" us, "$7" GB/s"}')
  c=$(grep -a -E '^ *536870912 ' "$LOG/B_pair${i}.log" | tail -n 1 | awk '{print $6" us, "$7" GB/s"}')
  echo "  pair${i}: 8MiB=[$a] 32MiB=[$b] 512MiB=[$c]"
done

echo "===== C: single 2-rank group (GPU0), full sweep"
mpirun --allow-run-as-root --host $N0:1,$N1:1 -np 2 \
  --map-by ppr:1:node --oversubscribe \
  --mca plm_rsh_args "-p 2222" --mca btl_tcp_if_include bond0 \
  "${COMMON[@]}" -x MUSA_VISIBLE_DEVICES=0 -x MTHREADS_VISIBLE_DEVICES=0 \
  "$MC/sendrecv_perf" -b 8M -e 512M -f 2 -g 1 > "$LOG/C_single_pair0.log" 2>&1
grep -a -E "^ *(8388608|33554432|536870912) " "$LOG/C_single_pair0.log" | tail -n 3

echo "===== D: path check (single 2-rank group with MCCL debug)"
mpirun --allow-run-as-root --host $N0:1,$N1:1 -np 2 \
  --map-by ppr:1:node --oversubscribe \
  --mca plm_rsh_args "-p 2222" --mca btl_tcp_if_include bond0 \
  "${COMMON[@]}" -x MUSA_VISIBLE_DEVICES=0 -x MTHREADS_VISIBLE_DEVICES=0 \
  -x MCCL_DEBUG=INFO -x MCCL_DEBUG_SUBSYS=INIT,NET \
  "$MC/sendrecv_perf" -b 32M -e 32M -f 2 -g 1 > "$LOG/D_path_2rank.log" 2>&1
echo "-- transport counts:"; grep -a -o -e "via NET/IB/[^ ]*" -e "via NET/Socket[^ ]*" "$LOG/D_path_2rank.log" | sort | uniq -c | sort -rn | head -n 6
echo "-- socket fallback:"; grep -a -c "NET/Socket" "$LOG/D_path_2rank.log" || true
echo "-- init lines:"; grep -a -m 3 -e "Using network" -e "GDRDMA" "$LOG/D_path_2rank.log" | cut -c1-150
echo "logs: $LOG"
