#!/bin/bash
# Run the original issue-2 probe once and print load + summary + verdict on one line.
cd /mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/three_issues/issue2_hostmem_read
L=$(cut -d' ' -f1 /proc/loadavg)
OUT=$(timeout 240 bash run_issue2_host.sh 256 2>&1 | grep -a -E 'SUMMARY|VERDICT' | tr '\n' ' ')
echo "host=$(hostname) load=$L :: $OUT"
