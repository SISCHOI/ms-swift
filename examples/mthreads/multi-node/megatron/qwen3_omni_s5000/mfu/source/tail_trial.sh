#!/bin/bash
# Tails of a trial's two node logs plus any traceback, to tell a hang from a dead rank.
R=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
T="${1:?trial name}"
for n in 0 1; do
    D=$(ls -d "$R/trials/$T/project/logs/"*/ 2>/dev/null | head -n 1)
    L="$D/train.node$n.log"
    echo "===== node$n  ($(wc -c < "$L" 2>/dev/null || echo 'no log') bytes)"
    echo "--- traceback / errors"
    grep -a -n -e "Traceback" -e "RuntimeError" -e "Error:" -e "unhandled" "$L" 2>/dev/null \
        | grep -v -e "Error loading" -e error_file -e "swift]" | head -n 5 | cut -c1-180
    echo "--- last 6 lines"
    tail -n 6 "$L" 2>/dev/null | cut -c1-180
    echo "--- QWEN lines"
    grep -a -o -e "QWEN_TOKEN_LOSS[^\"]\{0,100\}" -e "QWEN_P2P_IMPL[^\"]\{0,80\}" "$L" 2>/dev/null | tail -n 3
done
