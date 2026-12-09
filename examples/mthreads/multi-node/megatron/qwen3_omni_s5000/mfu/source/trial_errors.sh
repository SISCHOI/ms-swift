#!/bin/bash
# First error blocks of a trial's two node logs (a failed run never prints a clean traceback in the
# summarised tail, so search the whole file).
R=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
T="${1:?trial name}"
D=$(ls -d "$R/trials/$T/project/logs/"*/ 2>/dev/null | head -n 1)
for n in 0 1; do
    L="$D/train.node$n.log"
    echo "===== node$n  $(wc -c < "$L" 2>/dev/null || echo missing) bytes"
    grep -a -n -e "Traceback" -e "RuntimeError" -e "MUSA error" -e "OutOfMemory" \
        -e "out of memory" -e "Unexpected result" -e "child failed" -e "ChildFailedError" \
        "$L" 2>/dev/null | grep -v -e "Error loading" -e "error_file" | head -n 6 | cut -c1-200
    echo "--- the lines after the first Traceback"
    awk '/Traceback \(most recent call last\)/{f=NR} f && NR>=f && NR<=f+14' "$L" 2>/dev/null | cut -c1-190
done
