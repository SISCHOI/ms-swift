#!/bin/bash
# 3.3.8 supplementary: single pair sweep (C) and the 16-rank group with the RoCE version pinned,
# each under a hard timeout so a hang cannot stall the test again.
export PATH=/usr/local/openmpi/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/musa/lib:/usr/local/musa/mudnn/lib:/usr/local/openmpi/lib:${LD_LIBRARY_PATH:-}
MC=/usr/local/musa/mccl_test
LOG=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/collect/mccl_p2p_338
N0=10.121.33.21; N1=10.121.33.23
cat > /root/hostfile_mccl <<EOF
$N0 slots=8
$N1 slots=8
EOF
BASE=(-x MCCL_PROTOS=2 -x MCCL_ALGOS=1 -x MCCL_BUFFSIZE=41943040 -x MCCL_IB_GID_INDEX=3
      -x MCCL_CROSS_NIC=1 -x MUSA_USERQ=1 -x MCCL_NET_SHARED_BUFFERS=0 -x PATH -x LD_LIBRARY_PATH)

echo "===== C (3.3.8): single 2-rank group, full sweep"
mpirun --allow-run-as-root --host $N0:1,$N1:1 -np 2 --map-by ppr:1:node --oversubscribe \
  --mca plm_rsh_args "-p 2222" --mca btl_tcp_if_include bond0 \
  "${BASE[@]}" -x MUSA_VISIBLE_DEVICES=0 -x MTHREADS_VISIBLE_DEVICES=0 \
  "$MC/sendrecv_perf" -b 8M -e 512M -f 2 -g 1 > "$LOG/C_single_pair0.log" 2>&1
grep -a -E "^ *(8388608|33554432|536870912) " "$LOG/C_single_pair0.log" | tail -n 3

echo "===== A1 (3.3.8): 16-rank group WITHOUT pinned RoCE version, 240 s timeout"
timeout 240 mpirun --allow-run-as-root -hostfile /root/hostfile_mccl -np 16 \
  --mca plm_rsh_args "-p 2222" --mca btl_tcp_if_include bond0 --map-by ppr:8:node \
  "${BASE[@]}" "$MC/sendrecv_perf" -b 8M -e 8M -f 2 -g 1 > "$LOG/A1_16rank_nover.log" 2>&1
rc=$?
docker exec mccl_p2p bash -c "pkill -9 -f sendrecv_perf; pkill -9 -f mpirun" 2>/dev/null
echo "rc=$rc (124 = timed out/hung)"; grep -a -E "^ *8388608 " "$LOG/A1_16rank_nover.log" | tail -n 1

echo "===== A2 (3.3.8): 16-rank group WITH MCCL_IB_ROCE_VERSION_NUM=2, 240 s timeout"
timeout 240 mpirun --allow-run-as-root -hostfile /root/hostfile_mccl -np 16 \
  --mca plm_rsh_args "-p 2222" --mca btl_tcp_if_include bond0 --map-by ppr:8:node \
  "${BASE[@]}" -x MCCL_IB_ROCE_VERSION_NUM=2 \
  "$MC/sendrecv_perf" -b 8M -e 8M -f 2 -g 1 > "$LOG/A2_16rank_rv2.log" 2>&1
rc=$?
docker exec mccl_p2p bash -c "pkill -9 -f sendrecv_perf; pkill -9 -f mpirun" 2>/dev/null
echo "rc=$rc (124 = timed out/hung)"; grep -a -E "^ *8388608 " "$LOG/A2_16rank_rv2.log" | tail -n 1

echo "===== A3 (3.3.8): 16-rank group, RoCE version pinned + no cross-nic, 240 s timeout"
timeout 240 mpirun --allow-run-as-root -hostfile /root/hostfile_mccl -np 16 \
  --mca plm_rsh_args "-p 2222" --mca btl_tcp_if_include bond0 --map-by ppr:8:node \
  -x MCCL_PROTOS=2 -x MCCL_ALGOS=1 -x MCCL_BUFFSIZE=41943040 -x MCCL_IB_GID_INDEX=3 \
  -x MCCL_CROSS_NIC=0 -x MUSA_USERQ=1 -x MCCL_NET_SHARED_BUFFERS=0 -x PATH -x LD_LIBRARY_PATH \
  -x MCCL_IB_ROCE_VERSION_NUM=2 \
  "$MC/sendrecv_perf" -b 8M -e 8M -f 2 -g 1 > "$LOG/A3_16rank_rv2_nocross.log" 2>&1
rc=$?
docker exec mccl_p2p bash -c "pkill -9 -f sendrecv_perf; pkill -9 -f mpirun" 2>/dev/null
echo "rc=$rc (124 = timed out/hung)"; grep -a -E "^ *8388608 " "$LOG/A3_16rank_rv2_nocross.log" | tail -n 1
