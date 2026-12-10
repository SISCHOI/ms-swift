#!/bin/bash
# Confirm the 32-rank group on four nodes also rides IB GDRDMA (no Socket fallback).
export PATH=/usr/local/openmpi/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/musa/lib:/usr/local/musa/mudnn/lib:/usr/local/openmpi/lib:${LD_LIBRARY_PATH:-}
MC=/usr/local/musa/mccl_test
LOG=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/collect/mccl_p2p4
cat > /root/hostfile_mccl4 <<EOF
10.121.32.16 slots=8
10.121.32.17 slots=8
10.121.32.10 slots=8
10.121.32.15 slots=8
EOF
mpirun --allow-run-as-root -hostfile /root/hostfile_mccl4 -np 32 \
  --mca plm_rsh_args "-p 2222" --mca btl_tcp_if_include bond0 --map-by ppr:8:node \
  -x MCCL_PROTOS=2 -x MCCL_ALGOS=1 -x MCCL_BUFFSIZE=41943040 -x MCCL_IB_GID_INDEX=3 \
  -x MCCL_CROSS_NIC=1 -x MUSA_USERQ=1 -x MCCL_NET_SHARED_BUFFERS=0 -x PATH -x LD_LIBRARY_PATH \
  -x MCCL_DEBUG=INFO -x MCCL_DEBUG_SUBSYS=INIT,NET \
  "$MC/sendrecv_perf" -b 32M -e 32M -f 2 -g 1 > "$LOG/F_path_32rank.log" 2>&1
echo "== transports used (32-rank / 4 nodes)"
grep -a -o -e "via NET/IB/[^ ]*" -e "via NET/Socket[^ ]*" "$LOG/F_path_32rank.log" | sed 's/via //' | sort | uniq -c | sort -rn | head -n 10
echo "== socket fallback count:"; grep -a -c "NET/Socket" "$LOG/F_path_32rank.log" || true
echo "== IB devices seen:"; grep -a -o "NET/IB/[0-9]*" "$LOG/F_path_32rank.log" | sort -u | tr '\n' ' '; echo
