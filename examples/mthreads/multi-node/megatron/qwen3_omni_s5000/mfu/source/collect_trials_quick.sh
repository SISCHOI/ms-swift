#!/bin/bash
# Collect one line of evidence per trial: step times, exit code, first error, transport evidence.
#   bash collect_trials_quick.sh r290_mccl_1 r291_tcp_1 ...
R=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
for t in "$@"; do
  d=$R/trials/$t
  L=$(ls $d/project/logs/*/train.node0.log 2>/dev/null | head -n 1)
  echo "=== $t"
  echo "  exit=$(cat $d/node0.exit 2>/dev/null) log=$( [ -n "$L" ] && echo ok || echo missing)"
  [ -z "$L" ] && continue
  printf '  steps: '; grep -a -o 'step=[0-9]* time=[0-9.]*' "$L" 2>/dev/null | tr '\n' ' '; echo
  printf '  transport: '; grep -a -m1 -o 'QWEN_P2P_TRANSPORT=mccl[^"]\{0,30\}' "$L" 2>/dev/null || true
  grep -a -m1 -o 'QWEN_P2P_IMPL rank 0[^,]\{0,60\}' "$L" 2>/dev/null || true
  grep -a -m1 -o 'QWEN_TCP_MESH rank 0[^;]\{0,40\}' "$L" 2>/dev/null || true
  printf '  error: '; grep -a -m1 -e 'RuntimeError' -e 'OutOfMemory' -e 'Traceback' -e 'staged only' "$L" 2>/dev/null | cut -c1-160; echo
done
