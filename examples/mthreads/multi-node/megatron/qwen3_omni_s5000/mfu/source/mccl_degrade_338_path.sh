#!/bin/bash
# 3.3.8 path evidence for the Socket-fallback variant (V2), single debug run.
export PATH=/usr/local/openmpi/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/musa/lib:/usr/local/musa/mudnn/lib:/usr/local/openmpi/lib:${LD_LIBRARY_PATH:-}
MC=/usr/local/musa/mccl_test
LOG=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/collect/mccl_degrade_338
mkdir -p "$LOG"
timeout 300 mpirun --allow-run-as-root --host 10.121.33.21:1,10.121.33.23:1 -np 2 \
  --map-by ppr:1:node --oversubscribe \
  --mca plm_rsh_args "-p 2222" --mca btl_tcp_if_include bond0 \
  -x MCCL_PROTOS=2 -x MCCL_ALGOS=1 -x MCCL_BUFFSIZE=41943040 -x MCCL_IB_GID_INDEX=3 \
  -x MCCL_CROSS_NIC=1 -x MUSA_USERQ=1 -x MCCL_NET_SHARED_BUFFERS=0 -x PATH -x LD_LIBRARY_PATH \
  -x MUSA_VISIBLE_DEVICES=0 -x MTHREADS_VISIBLE_DEVICES=0 \
  -x MCCL_IB_DISABLE=1 -x MCCL_DEBUG=INFO -x MCCL_DEBUG_SUBSYS=INIT,NET \
  "$MC/sendrecv_perf" -b 32M -e 32M -f 2 -g 1 > "$LOG/V_V2_ib_disable.log" 2>&1
rc=$?
ib=$(grep -a -c "NET/IB" "$LOG/V_V2_ib_disable.log" 2>/dev/null || echo 0)
sock=$(grep -a -c "NET/Socket" "$LOG/V_V2_ib_disable.log" 2>/dev/null || echo 0)
echo "V2_338_ib_disable rc=$rc ib=$ib socket=$sock"
grep -a -m 2 -e "TOPO Detect Failed" -e "Via Socket" "$LOG/V_V2_ib_disable.log" | cut -c1-140
docker exec mccl_p2p bash -c "pkill -9 -f sendrecv_perf; pkill -9 -f mpirun" 2>/dev/null
