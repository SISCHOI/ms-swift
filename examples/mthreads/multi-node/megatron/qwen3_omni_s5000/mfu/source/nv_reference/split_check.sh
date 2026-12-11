#!/bin/bash
# Split checks, each with its own short timeout, output to files so nothing blocks the pty.
B=/home/mccxadmin/nv_ref/nccl-tests/build/sendrecv_perf
echo "== log of last mpirun pair0: $(wc -l < /tmp/nv_pairs/B_pair0.log 2>/dev/null) lines"
head -n 8 /tmp/nv_pairs/B_pair0.log 2>/dev/null | cut -c1-180
echo "== ldd"; ldd "$B" 2>&1 | grep -e "not found" -e nccl -e mpi -e cuda | head -n 5
echo "== run binary alone, 20s cap, env minimal"
timeout -k 3 20 env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=/home/mccxadmin "$B" -b 8M -e 8M -g 1 > /tmp/nv_direct.log 2>&1
echo "rc=$? lines=$(wc -l < /tmp/nv_direct.log)"
grep -a -e "NCCL" -e "#" -e "rror" -e "rank" /tmp/nv_direct.log | head -n 6 | cut -c1-180
pkill -9 -f sendrecv_perf 2>/dev/null
