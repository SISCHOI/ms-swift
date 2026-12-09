#!/bin/bash
# Find the in-process P2P unit results (rank lines + aggregate) in a trial log.
R=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
t=${1:-r301_pp2_338_tcp}
L=$(ls $R/trials/$t/project/logs/*/train.node0.log 2>/dev/null | head -n 1)
echo "log=$L"
echo "--- any line with P2P_UNIT and a number"
grep -a -n "P2P_UNIT" "$L" 2>/dev/null | grep -v "armed" | head -n 12 | cut -c1-320
echo "--- lines mentioning mccl/tcp unit results"
grep -a -n -e "unit " -e "us/turn" -e "MiB" "$L" 2>/dev/null | grep -i -e p2p -e mccl -e tcp | head -n 12 | cut -c1-320
