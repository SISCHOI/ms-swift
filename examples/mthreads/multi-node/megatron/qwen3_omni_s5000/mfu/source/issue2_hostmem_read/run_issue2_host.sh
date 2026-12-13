#!/bin/bash
# Issue 2: is the host memory that the 3.3.8 driver allocates slow to read from the CPU?
# Runs on the HOST (no container, no root, no torch, no MCCL, no network).
#   bash run_issue2_host.sh [MiB]        -> prints the two numbers that matter and a verdict
set -u
R=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
MIB="${1:-256}"
echo "host=$(hostname -s)"
echo -n "driver="; cat /proc/driver/musa/version 2>/dev/null || mthreads-gmi -q | grep -m1 'Driver Version'
python3 "$R/three_issues/issue2_hostmem_read/probe_hostmap.py" "$MIB" 2>&1 | tee "/tmp/issue2_$(hostname -s).log" | \
    grep -E '^(host|kernel|libmusa|muDriverGetVersion)|CPU read|read MiB/s by size'
a=$(grep '^\[muMemAllocHost\] CPU read' "/tmp/issue2_$(hostname -s).log" | awk '{print $4}')
b=$(grep '^\[plain+register\] CPU read' "/tmp/issue2_$(hostname -s).log" | awk '{print $4}')
c=$(grep '^\[plain\] CPU read' "/tmp/issue2_$(hostname -s).log" | awk '{print $4}')
echo "SUMMARY drv_alloc=${a:-NA} plain_registered=${b:-NA} plain=${c:-NA} MiB/s"
if [ -n "${a:-}" ] && [ -n "${b:-}" ]; then
  awk -v a="$a" -v b="$b" 'BEGIN{r=b/a; printf "VERDICT registered/drv = %.1fx  %s\n", r, (r>=5?"SLOW-DRV-ALLOC (anomaly reproduces)":"normal")}'
fi
