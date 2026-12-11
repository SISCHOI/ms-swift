#!/bin/bash
# Clean our mpirun/perf processes and report what (if anything) is left, both nodes.
for p in $(pgrep -f "nccl-tests/build/.*_perf" 2>/dev/null); do kill -9 "$p" 2>/dev/null; done
for p in $(pgrep -x mpirun 2>/dev/null); do kill -9 "$p" 2>/dev/null; done
for p in $(pgrep -f "prterun|orted|prte" 2>/dev/null); do kill -9 "$p" 2>/dev/null; done
sleep 1
echo "host=$(hostname) perf_left=$(pgrep -fc '_perf' 2>/dev/null || echo 0) mpirun_left=$(pgrep -c -x mpirun 2>/dev/null || echo 0) gpu_busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>1000' | wc -l)"
echo "mpirun=$(command -v mpirun) version=$(mpirun --version 2>/dev/null | head -n1)"
echo "ssh_to_peer: $(timeout 8 ssh -o BatchMode=yes -o StrictHostKeyChecking=no 10.10.142.232 hostname 2>&1 | tail -n1)"
