#!/bin/bash
# Where is a stuck 4-node run? Last log lines, GPU utilisation, and whether step 1 started.
R=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
t=${1:-r313_pp4_mccl}
d=$R/trials/$t
L=$(ls $d/project/logs/*/train.node0.log 2>/dev/null | head -n 1)
echo "=== $t  exit=$(cat $d/node0.exit 2>/dev/null)"
echo "-- last 12 log lines"
tail -n 12 "$L" 2>/dev/null | cut -c1-170
echo "-- transport / trace lines"
grep -a -m2 -e "QWEN_P2P_TRANSPORT" -e "QWEN_TCP_MESH" -e "QWEN_P2P_IMPL" "$L" 2>/dev/null | cut -c1-160
echo "-- step / epoch lines"
grep -a -m3 -e "step=" -e "Epoch" -e "iteration" "$L" 2>/dev/null | cut -c1-140
echo "-- gpu utilisation now"
mthreads-gmi 2>/dev/null | grep -E "^[0-9]+ " | awk -F"|" '{printf "%s|", $3}' | cut -c1-120
echo
echo "-- container"
docker ps --format '{{.Names}} {{.Status}}' | grep musa-sft
