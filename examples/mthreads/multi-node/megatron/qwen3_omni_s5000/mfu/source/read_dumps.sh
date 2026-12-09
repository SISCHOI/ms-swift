#!/bin/bash
# Print the top Python frames from the newest faulthandler dumps of a trial.
R=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
T="${1:?trial}"
D="$R/trials/$T"
cd "$D" 2>/dev/null || { echo "no trial dir $D"; exit 1; }
for f in $(ls -t faulthandler.rank*.log 2>/dev/null | head -n 2); do
    echo "===== $f"
    grep -e "File " -e "Thread " "$f" | head -n 16 | cut -c1-175
done
