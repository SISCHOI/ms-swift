#!/bin/bash
# Clean ONLY our probe containers (by command line match on probe_mccl32.py), then check both nodes are idle.
for h in 10.121.32.16 10.121.32.17; do
  echo "=== $h"
  ssh -o BatchMode=yes -o StrictHostKeyChecking=no $h '
    for c in $(docker ps -q --filter "ancestor=dockerhub.kubekey.local/his-test/training-suite:v2.2.0" 2>/dev/null); do
      cmd=$(docker inspect $c --format "{{.Config.Cmd}}" 2>/dev/null)
      case "$cmd" in *probe_mccl32.py*) docker rm -f $c >/dev/null 2>&1 && echo "removed ours: $c";; esac
    done
    pkill -9 -f "torchrun --nnodes 2 --node_rank" 2>/dev/null
    echo "gpus_busy=$(mthreads-gmi | grep -c -v "0MiB(81920MiB)")"
    echo "non-k8s containers: $(docker ps --format "{{.Names}}" | grep -v -c k8s_)"
  ' 2>/dev/null
done
