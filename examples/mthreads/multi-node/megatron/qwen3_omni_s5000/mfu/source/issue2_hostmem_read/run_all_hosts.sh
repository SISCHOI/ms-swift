#!/bin/bash
# Run the issue-2 probe on every candidate host and collect one summary line per host.
R=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
for h in 10.121.33.21 10.121.33.23 10.121.33.20 10.121.32.16 10.121.32.17 10.121.32.10 10.121.32.15; do
  echo "=== $h"
  ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=8 "$h" "bash $R/three_issues/issue2_hostmem_read/run_issue2_host.sh 256" 2>&1 | grep -E '^(host|driver|SUMMARY|VERDICT)|read MiB/s by size'
done
