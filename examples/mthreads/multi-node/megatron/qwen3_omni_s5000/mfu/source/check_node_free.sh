#!/bin/bash
# Check driver, free GPUs and foreign containers before taking two nodes for the 3.3.8 test.
d=$(mthreads-gmi -q 2>/dev/null | grep -m 1 "Driver Version" | sed 's/.*: *//')
g=$(mthreads-gmi 2>/dev/null | grep -c '0MiB')
busy=$(mthreads-gmi 2>/dev/null | grep -c -v '0MiB(81920MiB)')
ours=$(docker ps --format '{{.Names}}' 2>/dev/null | grep -c 'musa-sft\|mccl_p2p')
all=$(docker ps -q 2>/dev/null | wc -l)
echo "host=$(hostname -s) driver=${d:-?} gpu_count_free=$g ours=$ours all_containers=$all"
