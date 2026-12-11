#!/bin/bash
# Clean OUR lingering NV probe processes (match by script name), then report GPU state.
for p in $(pgrep -f "probe_nccl16.py" 2>/dev/null); do kill -9 "$p" 2>/dev/null; done
for p in $(pgrep -f "torchrun --nnodes 2" 2>/dev/null); do kill -9 "$p" 2>/dev/null; done
for p in $(pgrep -f "run_nccl_torchrun.sh" 2>/dev/null); do kill -9 "$p" 2>/dev/null; done
sleep 2
echo "host=$(hostname) ours_left=$(pgrep -f -c 'probe_nccl16.py|torchrun --nnodes 2' 2>/dev/null || echo 0)"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk '{printf "g%s=%sMiB/%s%% ", $1, $2, $3} END{print ""}'
echo "foreign:"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | head -n 4
