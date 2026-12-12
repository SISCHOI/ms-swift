#!/bin/bash
# Single-machine repro matrix on one MUSA container: mccl (2 GPUs, no IB needed) x {p2p_first, ar_first} x {lazy, eager}
set -u
cd /repro/three_issues/bugpack
export MCCL_SOCKET_IFNAME=lo MCCL_IB_DISABLE=1 MCCL_DEBUG=WARN   # loopback only, no IB
for order in p2p_first ar_first; do
  for eager in 0 1; do
    BACKEND=mccl ORDER=$order EAGER=$eager MASTER_PORT=$((29600 + RANDOM % 200)) MTHREADS_VISIBLE_DEVICES=0,1 timeout 200 bash run_single_machine.sh 2>&1 | grep -a -e 'VERDICT' -e 'rc0=' -e '\] rank=' -e 'WARN' -e 'Error' | sed 's/^.*\(MCCL\|\]\)/\1/' | head -n 14
    echo
  done
done
