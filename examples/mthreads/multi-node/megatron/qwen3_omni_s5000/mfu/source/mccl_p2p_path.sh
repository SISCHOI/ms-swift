#!/bin/bash
# Confirm the fabric path (NET/IB GDRDMA vs Socket) and summarise the 16-rank P2P matrix.
export PATH=/usr/local/openmpi/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/musa/lib:/usr/local/musa/mudnn/lib:/usr/local/openmpi/lib:${LD_LIBRARY_PATH:-}
MC=/usr/local/musa/mccl_test
LOG=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/collect/mccl_p2p
COMMON=(-x MCCL_PROTOS=2 -x MCCL_ALGOS=1 -x MCCL_BUFFSIZE=41943040 -x MCCL_IB_GID_INDEX=3
        -x MCCL_CROSS_NIC=1 -x MUSA_USERQ=1 -x MCCL_NET_SHARED_BUFFERS=0 -x PATH -x LD_LIBRARY_PATH)

echo "===== path check: single 2-rank group with MCCL debug"
mpirun --allow-run-as-root --host 10.121.32.16:1,10.121.32.17:1 -np 2 \
  --map-by ppr:1:node --oversubscribe \
  --mca plm_rsh_args "-p 2222" --mca btl_tcp_if_include bond0 \
  "${COMMON[@]}" -x MUSA_VISIBLE_DEVICES=0 -x MTHREADS_VISIBLE_DEVICES=0 \
  -x MCCL_DEBUG=INFO -x MCCL_DEBUG_SUBSYS=INIT,NET \
  "$MC/sendrecv_perf" -b 32M -e 32M -f 2 -g 1 > "$LOG/E_path_2rank.log" 2>&1
echo "-- transport lines:"
grep -a -o -e "NET/IB[^ ,]*" -e "GDRDMA" -e "NET/Socket[^ ,]*" -e "via NET[^ ,]*" "$LOG/E_path_2rank.log" | sort | uniq -c | sort -rn | head -n 8
echo "-- init summary:"
grep -a -e "Using network" -e "via" -e "GDRDMA" "$LOG/E_path_2rank.log" | head -n 6 | cut -c1-170

echo "===== 16-rank P2P matrix summary (from Test B log)"
M16="$LOG/B_p2pmatrix_16rank.log"
grep -a -n -e "GPU" -e "CPU" "$M16" | head -n 8 | cut -c1-140
echo "-- matrix block count (16x16 expected twice: bandwidth and latency):"
grep -a -c "NOTE: The MUSA Samples" "$M16"
