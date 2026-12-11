#!/bin/bash
# Minimal mpirun + nccl-tests 2-rank on H200 node0; output to file, hard timeout on the whole mpirun
# via `timeout -k` so children get SIGKILL too. Prints the diagnostic lines afterwards.
set -u
export PATH=/home/mccxadmin/.local/bin:/usr/local/bin:$PATH
SRC=/home/mccxadmin/nv_ref/nccl-tests
LOG=/tmp/nv_mpirun_min.log; : > "$LOG"
timeout -k 5 90 mpirun --allow-run-as-root \
  --host 10.10.142.231:1,10.10.142.232:1 -np 2 --map-by ppr:1:node --oversubscribe \
  --mca btl_tcp_if_include bond0 \
  -x NCCL_DEBUG=INFO -x NCCL_SOCKET_IFNAME=bond0 \
  -x PATH -x LD_PRELOAD=/home/mccxadmin/nccl_2289/libnccl.so.2 \
  "$SRC/build/all_reduce_perf" -b 8M -e 8M -g 1 >> "$LOG" 2>&1
echo "mpirun rc=$?"
pkill -9 -f "_perf" 2>/dev/null; pkill -9 -x mpirun 2>/dev/null
echo "lines=$(wc -l < $LOG)"
grep -a -e "NCCL WARN" -e "NCCL ERROR" -e "NCCL version" -e "Using network" -e "NET/IB : Using" \
     -e "Bootstrap" -e "rror" -e "orphaned" -e "not found" -e "exited" "$LOG" \
  | sed 's/^.*\(NCCL\|\[rank\|mpirun\)/\1/' | sort | uniq -c | sort -rn | head -n 10 | cut -c1-220
echo "--- tail:"; tail -n 4 "$LOG" | cut -c1-200
