#!/bin/bash
# One-shot: driver version, load, free GPUs, then the issue-2 minimal unit (CPU read of 1 MiB driver
# memory vs GPU read) and the host facts. Safe to run on any MUSA host; ~20 s, 1 GPU.
R=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
D=$R/three_issues/issue2_hostmem_read
echo "host=$(hostname)"
echo "driver=$(mthreads-gmi 2>/dev/null | grep -i 'driver version' | awk '{print $NF}')"
echo "load=$(cut -d' ' -f1-3 /proc/loadavg)"
echo "gpus_free=$(bash $R/three_issues/check_idle_musa.sh 2>&1 | grep -oE 'gpus_free=[0-9]+')"
echo "bios=$(cat /sys/class/dmi/id/bios_version 2>/dev/null) board=$(cat /sys/class/dmi/id/product_name 2>/dev/null)"
echo "--- probe_min_unit:"
cd "$D" && timeout 90 python3 probe_min_unit.py 2>&1 | grep -E 'RESULT|Error|error' | tail -n 3
