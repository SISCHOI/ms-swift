#!/bin/bash
# Dump the RoCE worker test failure context.
R=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
T="${1:-t1}"
for n in 0 1; do
    f="$R/collect/roce_worker_$T/node$n.log"
    echo "===== node$n ($(wc -c < "$f" 2>/dev/null || echo missing) bytes)"
    grep -a -A16 "Traceback" "$f" 2>/dev/null | head -n 20 | cut -c1-190
    echo "--- last 8"
    tail -n 8 "$f" 2>/dev/null | cut -c1-180
done
