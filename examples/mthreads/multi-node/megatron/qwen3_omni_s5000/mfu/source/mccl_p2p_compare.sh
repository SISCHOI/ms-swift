#!/bin/bash
# Finish the comparison: single 2-rank pair with a full size sweep, plus 32 MiB rows from every
# concurrent pair, and the same 32 MiB row from the 16-rank group run.
export PATH=/usr/local/openmpi/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/musa/lib:/usr/local/musa/mudnn/lib:/usr/local/openmpi/lib:${LD_LIBRARY_PATH:-}
MC=/usr/local/musa/mccl_test
LOG=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/collect/mccl_p2p
COMMON=(-x MCCL_PROTOS=2 -x MCCL_ALGOS=1 -x MCCL_BUFFSIZE=41943040 -x MCCL_IB_GID_INDEX=3
        -x MCCL_CROSS_NIC=1 -x MUSA_USERQ=1 -x MCCL_NET_SHARED_BUFFERS=0 -x PATH -x LD_LIBRARY_PATH)

echo "===== TEST C: single 2-rank group (GPU0 both nodes), full sweep"
mpirun --allow-run-as-root --host 10.121.32.16:1,10.121.32.17:1 -np 2 \
  --map-by ppr:1:node --oversubscribe \
  --mca plm_rsh_args "-p 2222" --mca btl_tcp_if_include bond0 \
  "${COMMON[@]}" -x MUSA_VISIBLE_DEVICES=0 -x MTHREADS_VISIBLE_DEVICES=0 \
  "$MC/sendrecv_perf" -b 8M -e 512M -f 2 -g 1 2>&1 | tee "$LOG/C_sendrecv_2rank_pair0.log" | grep -E "^ +[0-9]+ " | tail -n 10

echo "===== 32 MiB row (33554432 B) per grouping"
echo "-- one 16-rank group (Test A):"
grep -E "^ *33554432 " "$LOG/A_sendrecv_16rank.log" | tail -n 1
echo "-- eight concurrent 2-rank groups (Test D):"
for i in 0 1 2 3 4 5 6 7; do
  printf "pair%s: %s\n" "$i" "$(grep -E "^ *33554432 " "$LOG/D_pair${i}.log" | tail -n 1)"
done
echo "-- single 2-rank group (Test C):"
grep -E "^ *33554432 " "$LOG/C_sendrecv_2rank_pair0.log" | tail -n 1
echo "===== 8 MiB (smallest, latency bound) per grouping"
echo "-- 16-rank group:"; grep -E "^ *8388608 " "$LOG/A_sendrecv_16rank.log" | tail -n 1
echo "-- pair0 concurrent:"; grep -E "^ *8388608 " "$LOG/D_pair0.log" | tail -n 1
echo "-- single pair:"; grep -E "^ *8388608 " "$LOG/C_sendrecv_2rank_pair0.log" | tail -n 1
