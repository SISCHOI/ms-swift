#!/bin/bash
# P2P grouping test, part 1: ONE 16-rank MCCL communicator (2 nodes x 8 GPUs).
# sendrecv_perf pairs rank i with rank i+n/2 (nccl-tests convention), i.e. 0<->8 ... 7<->15.
export PATH=/usr/local/openmpi/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/musa/lib:/usr/local/musa/mudnn/lib:/usr/local/openmpi/lib:${LD_LIBRARY_PATH:-}
MC=/usr/local/musa/mccl_test
LOG=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/collect/mccl_p2p
mkdir -p "$LOG"
cat > /root/hostfile_mccl <<EOF
10.121.32.16 slots=8
10.121.32.17 slots=8
EOF
COMMON_ENV=(-x MCCL_PROTOS=2 -x MCCL_ALGOS=1 -x MCCL_BUFFSIZE=41943040 -x MCCL_IB_GID_INDEX=3
            -x MCCL_CROSS_NIC=1 -x MUSA_USERQ=1 -x MCCL_NET_SHARED_BUFFERS=0 -x PATH -x LD_LIBRARY_PATH)
MPI=(mpirun --allow-run-as-root -hostfile /root/hostfile_mccl --mca plm_rsh_args "-p 2222"
     --mca btl_tcp_if_include bond0 --map-by ppr:8:node)

echo "===== TEST A: single 16-rank group, sendrecv_perf"
"${MPI[@]}" -np 16 "${COMMON_ENV[@]}" \
  "$MC/sendrecv_perf" -b 8M -e 512M -f 2 -g 1 2>&1 | tee "$LOG/A_sendrecv_16rank.log" | tail -n 18

echo "===== TEST B: single 16-rank group, p2pBandwidthLatencyTest (bias matrix)"
"${MPI[@]}" -np 16 "${COMMON_ENV[@]}" \
  "$MC/p2pBandwidthLatencyTest" 2>&1 | tee "$LOG/B_p2pmatrix_16rank.log" | tail -n 40
echo "logs in $LOG"
