#!/bin/bash
# First error + resource lines of a 4-node trial (each node's log, first failure wins).
R=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
t=${1:-r310_pp4_tcp}
d=$R/trials/$t
L=$(ls $d/project/logs/*/train.node0.log 2>/dev/null | head -n 1)
echo "=== $t  exit=$(cat $d/node0.exit 2>/dev/null) log=$L"
[ -z "$L" ] && exit 0
echo "-- error types (all ranks)"
grep -a -o -e "RuntimeError: [^\"]\{0,110\}" -e "OutOfMemoryError[^\"]\{0,60\}" -e "torch.OutOfMemoryError" "$L" 2>/dev/null | sort | uniq -c | head -n 6
echo "-- first traceback tail"
N=$(grep -a -n "Traceback" "$L" 2>/dev/null | head -n 1 | cut -d: -f1)
[ -n "$N" ] && sed -n "$((N)),$((N+60))p" "$L" | grep -a -e "File \"" -e "Error" | tail -n 12 | cut -c1-170
echo "-- peak memory / OOM lines"
grep -a -m4 -e "out of memory" -e "Tried to allocate" -e "GiB" "$L" 2>/dev/null | tail -n 4 | cut -c1-170
