#!/bin/bash
# Issue 1 double-check: re-run the RoCE multi-rank init probe on two nodes, both shapes.
#   shape A: 8 ranks/node  (expected: stack smashing at MCCL IB init)
#   shape B: 1 rank/node   (expected: clean init, P2P result printed)
# Run on node0 (10.121.32.16). Each shape uses the campaign's own run_probe_mccl32.sh unchanged.
set -u
R=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
cd "$R"
echo "gpus_free_node0=$(mthreads-gmi | grep -c '0MiB(81920MiB)')"
for shape in A B; do
  nproc=8; [ "$shape" = B ] && nproc=1
  tag="dc_${shape}_p${nproc}"
  ssh -o BatchMode=yes -o StrictHostKeyChecking=no 10.121.32.17 "cd $R && node_rank=1 NNODES=2 NPROC=$nproc PORT=29791 TAG=$tag MASTER_ADDR=10.121.32.16 setsid nohup bash source/run_probe_mccl32.sh > /tmp/launch_dc_$shape.log 2>&1 < /dev/null &" 2>/dev/null
  sleep 12
  node_rank=0 NNODES=2 NPROC=$nproc PORT=29791 TAG=$tag MASTER_ADDR=10.121.32.16 bash source/run_probe_mccl32.sh > /tmp/dc_node0_$shape.log 2>&1
  sleep 3
  echo "=== shape $shape (nproc=$nproc)"
  cat /tmp/dc_node0_$shape.log | cut -c1-200
  echo "--- node1"
  ssh -o BatchMode=yes -o StrictHostKeyChecking=no 10.121.32.17 "cat /tmp/launch_dc_$shape.log" 2>/dev/null | cut -c1-200
  f="$R/collect/probe_mccl32_$tag/node0.log"
  echo "stack_smashing_lines=$(grep -a -c 'stack smashing' "$f" 2>/dev/null)"
  grep -a -h 'PROBE_RESULT' "$f" 2>/dev/null | head -2 | cut -c1-200
  sleep 5
done
