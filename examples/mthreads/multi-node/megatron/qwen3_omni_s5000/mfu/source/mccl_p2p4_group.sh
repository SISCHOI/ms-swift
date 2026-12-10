#!/bin/bash
# Four-node (32 GPU) P2P grouping test, part 1: one 32-rank group vs eight 4-rank groups,
# plus 8 independent 2-rank groups on each adjacent hop.
export PATH=/usr/local/openmpi/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/musa/lib:/usr/local/musa/mudnn/lib:/usr/local/openmpi/lib:${LD_LIBRARY_PATH:-}
MC=/usr/local/musa/mccl_test
LOG=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/collect/mccl_p2p4
mkdir -p "$LOG"
N16=10.121.32.16; N17=10.121.32.17; N10=10.121.32.10; N15=10.121.32.15
cat > /root/hostfile_mccl4 <<EOF
$N16 slots=8
$N17 slots=8
$N10 slots=8
$N15 slots=8
EOF
COMMON=(-x MCCL_PROTOS=2 -x MCCL_ALGOS=1 -x MCCL_BUFFSIZE=41943040 -x MCCL_IB_GID_INDEX=3
        -x MCCL_CROSS_NIC=1 -x MUSA_USERQ=1 -x MCCL_NET_SHARED_BUFFERS=0 -x PATH -x LD_LIBRARY_PATH)

echo "===== placement: 32 ranks, 8 per node"
mpirun --allow-run-as-root -hostfile /root/hostfile_mccl4 -np 32 \
  --mca plm_rsh_args "-p 2222" --mca btl_tcp_if_include bond0 --map-by ppr:8:node \
  -x PATH -x LD_LIBRARY_PATH bash -c 'echo "$OMPI_COMM_WORLD_RANK $(hostname)"' 2>/dev/null | sort -n | awk '{print $1, $2}' | awk 'NR<=4 || NR>=29'

echo "===== A: single 32-rank group, sendrecv_perf"
mpirun --allow-run-as-root -hostfile /root/hostfile_mccl4 -np 32 \
  --mca plm_rsh_args "-p 2222" --mca btl_tcp_if_include bond0 --map-by ppr:8:node \
  "${COMMON[@]}" "$MC/sendrecv_perf" -b 8M -e 512M -f 2 -g 1 > "$LOG/A_sendrecv_32rank.log" 2>&1
grep -a -E "^ *(8388608|33554432|536870912) " "$LOG/A_sendrecv_32rank.log" | tail -n 3
grep -a "Avg bus bandwidth" "$LOG/A_sendrecv_32rank.log" | tail -n 1

echo "===== B: eight concurrent 2-rank groups on each adjacent hop"
for pair in "16-17 $N16 $N17" "17-10 $N17 $N10" "10-15 $N10 $N15"; do
  set -- $pair; tag=$1; left=$2; right=$3
  for i in 0 1 2 3 4 5 6 7; do
    mpirun --allow-run-as-root --host $left:1,$right:1 -np 2 \
      --map-by ppr:1:node --oversubscribe \
      --mca plm_rsh_args "-p 2222" --mca btl_tcp_if_include bond0 \
      "${COMMON[@]}" -x MUSA_VISIBLE_DEVICES=$i -x MTHREADS_VISIBLE_DEVICES=$i \
      "$MC/sendrecv_perf" -b 8M -e 512M -f 2 -g 1 > "$LOG/B_${tag}_pair${i}.log" 2>&1 &
  done
  wait
  echo "-- hop $tag"
  for i in 0 1 2 3 4 5 6 7; do
    printf "  pair%s: %s\n" "$i" "$(grep -a -E '^ *33554432 ' "$LOG/B_${tag}_pair${i}.log" | tail -n 1 | awk '{print $6" us, "$7" GB/s"}')"
  done
done

echo "===== C: eight concurrent 4-rank groups (GPU i across all four nodes)"
for i in 0 1 2 3 4 5 6 7; do
  mpirun --allow-run-as-root -hostfile /root/hostfile_mccl4 -np 4 \
    --map-by ppr:1:node --oversubscribe \
    --mca plm_rsh_args "-p 2222" --mca btl_tcp_if_include bond0 \
    "${COMMON[@]}" -x MUSA_VISIBLE_DEVICES=$i -x MTHREADS_VISIBLE_DEVICES=$i \
    "$MC/sendrecv_perf" -b 8M -e 512M -f 2 -g 1 > "$LOG/C_group4_gpu${i}.log" 2>&1 &
done
wait
echo "-- per 4-rank group, 32 MiB / 512 MiB"
for i in 0 1 2 3 4 5 6 7; do
  a=$(grep -a -E '^ *33554432 ' "$LOG/C_group4_gpu${i}.log" | tail -n 1 | awk '{print $6" us, "$7" GB/s"}')
  b=$(grep -a -E '^ *536870912 ' "$LOG/C_group4_gpu${i}.log" | tail -n 1 | awk '{print $6" us, "$7" GB/s"}')
  echo "  gpu${i}: 32MiB=[$a]  512MiB=[$b]"
done
