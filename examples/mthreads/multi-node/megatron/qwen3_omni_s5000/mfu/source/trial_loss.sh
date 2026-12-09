#!/bin/bash
# First-step loss (and the tqdm loss lines) of two trials, for the numeric gate of an A/B.
R=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
for T in "$@"; do
    D=$(ls -d "$R/trials/$T/project/logs/"*/ 2>/dev/null | head -n 1)
    echo -n "$T: "
    grep -a -o "'loss': [0-9.]*" "$D/train.node1.log" 2>/dev/null | head -n 4 | tr '\n' ' '
    echo
done
