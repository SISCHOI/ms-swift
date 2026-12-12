#!/bin/bash
# Single-machine driver for repro_minimal.py: two plain python processes, no torchrun.
#   BACKEND=nccl|mccl|gloo ORDER=p2p_first|ar_first [EAGER=1] bash run_single_machine.sh
# Prints the two processes' step lines and a one-line verdict.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
export BACKEND="${BACKEND:-nccl}" ORDER="${ORDER:-p2p_first}" EAGER="${EAGER:-0}"
export WORLD_SIZE=2 MASTER_ADDR=127.0.0.1 MASTER_PORT="${MASTER_PORT:-29571}" TIMEOUT_S="${TIMEOUT_S:-60}"
LOG="$HERE/logs"; mkdir -p "$LOG"
TAG="${BACKEND}_${ORDER}_eager${EAGER}_$$"
pkill -f "repro_minimal.py" 2>/dev/null; sleep 0.5
RANK=1 python3 "$HERE/repro_minimal.py" > "$LOG/$TAG.r1.log" 2>&1 &
P1=$!
sleep 2
RANK=0 timeout $((TIMEOUT_S + 40)) python3 "$HERE/repro_minimal.py" > "$LOG/$TAG.r0.log" 2>&1
RC0=$?
wait $P1 2>/dev/null; RC1=$?
echo "=== $TAG  rc0=$RC0 rc1=$RC1"
for r in 0 1; do
  echo "--- rank$r"; grep -a -e '\] rank=' -e 'Error' -e 'error' -e 'WARN' "$LOG/$TAG.r$r.log" | sed 's/^.*\(NCCL\|MCCL\|\]\)/\1/' | head -n 8 | cut -c1-190
done
done0=$(grep -c 'DONE' "$LOG/$TAG.r0.log"); done1=$(grep -c 'DONE' "$LOG/$TAG.r1.log")
if [ "$done0" = 1 ] && [ "$done1" = 1 ]; then V=PASS; else V=FAIL; fi
echo "VERDICT $TAG $V"
echo "$TAG $V rc0=$RC0 rc1=$RC1" >> "$LOG/summary.txt"
