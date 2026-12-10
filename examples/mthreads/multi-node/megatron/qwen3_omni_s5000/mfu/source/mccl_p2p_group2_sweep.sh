#!/bin/bash
# Re-run the eight concurrent 2-rank groups with a full size sweep so 32 MiB (the PP tensor size)
# can be compared against the single 16-rank group run.
export PATH=/usr/local/openmpi/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/musa/lib:/usr/local/musa/mudnn/lib:/usr/local/openmpi/lib:${LD_LIBRARY_PATH:-}
MC=/usr/local/musa/mccl_test
LOG=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/collect/mccl_p2p
COMMON=(-x MCCL_PROTOS=2 -x MCCL_ALGOS=1 -x MCCL_BUFFSIZE=41943040 -x MCCL_IB_GID_INDEX=3
        -x MCCL_CROSS_NIC=1 -x MUSA_USERQ=1 -x MCCL_NET_SHARED_BUFFERS=0 -x PATH -x LD_LIBRARY_PATH)
for i in 0 1 2 3 4 5 6 7; do
  mpirun --allow-run-as-root --host 10.121.32.16:1,10.121.32.17:1 -np 2 \
    --map-by ppr:1:node --oversubscribe \
    --mca plm_rsh_args "-p 2222" --mca btl_tcp_if_include bond0 \
    "${COMMON[@]}" -x MUSA_VISIBLE_DEVICES=$i -x MTHREADS_VISIBLE_DEVICES=$i \
    "$MC/sendrecv_perf" -b 8M -e 512M -f 2 -g 1 > "$LOG/D2_pair${i}.log" 2>&1 &
done
wait
echo "===== 8 concurrent 2-rank groups: per-pair 8 MiB / 32 MiB / 512 MiB"
for i in 0 1 2 3 4 5 6 7; do
  a=$(grep -E "^ *8388608 "  "$LOG/D2_pair${i}.log" | tail -n 1 | awk '{print $6, $7}')
  b=$(grep -E "^ *33554432 " "$LOG/D2_pair${i}.log" | tail -n 1 | awk '{print $6, $7}')
  c=$(grep -E "^ *536870912 " "$LOG/D2_pair${i}.log" | tail -n 1 | awk '{print $6, $7}')
  echo "pair${i}: 8MiB=[${a}] us,GB/s  32MiB=[${b}]  512MiB=[${c}]"
done
echo "===== errors?"
grep -c -i -e "error" -e "failed" "$LOG"/D2_pair*.log 2>/dev/null | grep -v ":0" | head -n 8 || echo "none"
