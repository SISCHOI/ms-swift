#!/bin/bash
# P2P grouping test, part 2: eight 2-rank MCCL groups (one per same-index GPU pair).
# C: a single 2-rank group (GPU0 on each node) for a baseline number.
# D: all eight pairs concurrently, each its own 2-rank group -- the layout a PP2/Qwen run uses.
export PATH=/usr/local/openmpi/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/musa/lib:/usr/local/musa/mudnn/lib:/usr/local/openmpi/lib:${LD_LIBRARY_PATH:-}
MC=/usr/local/musa/mccl_test
LOG=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/collect/mccl_p2p
mkdir -p "$LOG"
COMMON=(-x MCCL_PROTOS=2 -x MCCL_ALGOS=1 -x MCCL_BUFFSIZE=41943040 -x MCCL_IB_GID_INDEX=3
        -x MCCL_CROSS_NIC=1 -x MUSA_USERQ=1 -x MCCL_NET_SHARED_BUFFERS=0 -x PATH -x LD_LIBRARY_PATH)

echo "===== TEST C: single 2-rank group (GPU0 of each node)"
mpirun --allow-run-as-root --host 10.121.32.16:1,10.121.32.17:1 -np 2 \
  --mca plm_rsh_args "-p 2222" --mca btl_tcp_if_include bond0 \
  "${COMMON[@]}" -x MUSA_VISIBLE_DEVICES=0 -x MTHREADS_VISIBLE_DEVICES=0 \
  "$MC/sendrecv_perf" -b 8M -e 512M -f 2 -g 1 2>&1 | tee "$LOG/C_sendrecv_2rank_pair0.log" | tail -n 9

echo "===== TEST D: eight concurrent 2-rank groups (GPU i <-> GPU i)"
for i in 0 1 2 3 4 5 6 7; do
  mpirun --allow-run-as-root --host 10.121.32.16:1,10.121.32.17:1 -np 2 \
    --map-by ppr:1:node --oversubscribe \
    --mca plm_rsh_args "-p 2222" --mca btl_tcp_if_include bond0 \
    "${COMMON[@]}" -x MUSA_VISIBLE_DEVICES=$i -x MTHREADS_VISIBLE_DEVICES=$i \
    "$MC/sendrecv_perf" -b 64M -e 512M -f 2 -g 1 > "$LOG/D_pair${i}.log" 2>&1 &
done
wait
echo "--- per-pair steady-state (512M) busbw:"
for i in 0 1 2 3 4 5 6 7; do
  line=$(grep -E "^ *536870912 " "$LOG/D_pair${i}.log" | tail -n 1)
  echo "pair${i}: ${line:-NO_DATA}"
done
echo "--- any errors?"
grep -l -i -e "error" -e "failed" -e "abort" "$LOG"/D_pair*.log 2>/dev/null | head -n 8 || echo "none"
