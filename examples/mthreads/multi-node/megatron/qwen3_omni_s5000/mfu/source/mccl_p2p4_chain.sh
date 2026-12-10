#!/bin/bash
# Four-node part 2: re-check the outlier pair, then run the full PP4-style chain pressure test
# (three adjacent hops concurrently, 24 pairs total).
export PATH=/usr/local/openmpi/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/musa/lib:/usr/local/musa/mudnn/lib:/usr/local/openmpi/lib:${LD_LIBRARY_PATH:-}
MC=/usr/local/musa/mccl_test
LOG=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/collect/mccl_p2p4
N16=10.121.32.16; N17=10.121.32.17; N10=10.121.32.10; N15=10.121.32.15
COMMON=(-x MCCL_PROTOS=2 -x MCCL_ALGOS=1 -x MCCL_BUFFSIZE=41943040 -x MCCL_IB_GID_INDEX=3
        -x MCCL_CROSS_NIC=1 -x MUSA_USERQ=1 -x MCCL_NET_SHARED_BUFFERS=0 -x PATH -x LD_LIBRARY_PATH)

echo "===== D: retest the outlier pair (hop 17-10, GPU4), three times"
for run in 1 2 3; do
  mpirun --allow-run-as-root --host $N17:1,$N10:1 -np 2 --map-by ppr:1:node --oversubscribe \
    --mca plm_rsh_args "-p 2222" --mca btl_tcp_if_include bond0 \
    "${COMMON[@]}" -x MUSA_VISIBLE_DEVICES=4 -x MTHREADS_VISIBLE_DEVICES=4 \
    "$MC/sendrecv_perf" -b 8M -e 512M -f 2 -g 1 > "$LOG/D_retest_1710_gpu4_run${run}.log" 2>&1
  printf "run%s: %s\n" "$run" "$(grep -a -E '^ *33554432 ' "$LOG/D_retest_1710_gpu4_run${run}.log" | tail -n 1 | awk '{print $6" us, "$7" GB/s"}')"
done

echo "===== E: PP4-style chain pressure -- all three hops (24 pairs) at once"
for hop in "16-17 $N16 $N17" "17-10 $N17 $N10" "10-15 $N10 $N15"; do
  set -- $hop; tag=$1; left=$2; right=$3
  for i in 0 1 2 3 4 5 6 7; do
    mpirun --allow-run-as-root --host $left:1,$right:1 -np 2 \
      --map-by ppr:1:node --oversubscribe \
      --mca plm_rsh_args "-p 2222" --mca btl_tcp_if_include bond0 \
      "${COMMON[@]}" -x MUSA_VISIBLE_DEVICES=$i -x MTHREADS_VISIBLE_DEVICES=$i \
      "$MC/sendrecv_perf" -b 8M -e 512M -f 2 -g 1 > "$LOG/E_chain_${tag}_pair${i}.log" 2>&1 &
  done
done
wait
echo "-- 32 MiB per pair under full chain load"
for tag in 16-17 17-10 10-15; do
  echo "hop $tag:"
  for i in 0 1 2 3 4 5 6 7; do
    printf "  pair%s: %s\n" "$i" "$(grep -a -E '^ *33554432 ' "$LOG/E_chain_${tag}_pair${i}.log" | tail -n 1 | awk '{print $6" us, "$7" GB/s"}')"
  done
done
echo "-- 512 MiB per pair under full chain load (hop 16-17 only, for brevity)"
for i in 0 1 2 3 4 5 6 7; do
  printf "  pair%s: %s\n" "$i" "$(grep -a -E '^ *536870912 ' "$LOG/E_chain_16-17_pair${i}.log" | tail -n 1 | awk '{print $6" us, "$7" GB/s"}')"
done
echo "-- errors?"
grep -l -i -e "error" -e "failed" "$LOG"/E_chain_*.log 2>/dev/null | head -n 6 || echo "none"
