#!/bin/bash
# Confirm the 16-rank single-group run also travels over IB GDRDMA, and show how ranks pair up.
export PATH=/usr/local/openmpi/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/musa/lib:/usr/local/musa/mudnn/lib:/usr/local/openmpi/lib:${LD_LIBRARY_PATH:-}
MC=/usr/local/musa/mccl_test
LOG=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/collect/mccl_p2p
cat > /root/hostfile_mccl <<EOF
10.121.32.16 slots=8
10.121.32.17 slots=8
EOF
mpirun --allow-run-as-root -hostfile /root/hostfile_mccl -np 16 \
  --mca plm_rsh_args "-p 2222" --mca btl_tcp_if_include bond0 --map-by ppr:8:node \
  -x MCCL_PROTOS=2 -x MCCL_ALGOS=1 -x MCCL_BUFFSIZE=41943040 -x MCCL_IB_GID_INDEX=3 \
  -x MCCL_CROSS_NIC=1 -x MUSA_USERQ=1 -x MCCL_NET_SHARED_BUFFERS=0 -x PATH -x LD_LIBRARY_PATH \
  -x MCCL_DEBUG=INFO -x MCCL_DEBUG_SUBSYS=INIT,NET \
  "$MC/sendrecv_perf" -b 32M -e 32M -f 2 -g 1 > "$LOG/F_path_16rank.log" 2>&1
echo "== transport (16-rank group)"
grep -a -o -e "via NET/IB/[^ ]*" -e "via NET/Socket[^ ]*" -e "GDRDMA" "$LOG/F_path_16rank.log" | sort | uniq -c | sort -rn | head -n 6
echo "== any socket fallback?"
grep -a -c "NET/Socket" "$LOG/F_path_16rank.log" || true
echo "== 32 MiB result (16-rank group)"
grep -a -E "^ *33554432 " "$LOG/F_path_16rank.log" | tail -n 1
echo "== rank/device mapping (first 4 + last 4)"
grep -a -E "^#  Rank" "$LOG/F_path_16rank.log" | head -n 4 | cut -c1-110
grep -a -E "^#  Rank" "$LOG/F_path_16rank.log" | tail -n 4 | cut -c1-110
