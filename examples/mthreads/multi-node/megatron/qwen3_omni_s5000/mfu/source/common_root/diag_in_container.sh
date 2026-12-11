#!/bin/bash
# Logs written by `docker exec ... > /tmp/x` live INSIDE the container. Read them there.
echo "host=$(hostname)"
for f in /tmp/la_p2p_first_1.n0.log /tmp/la_p2p_first_1.n1.log; do
  docker exec mccl_la bash -c "[ -f $f ] && { echo \"=== \$f (\$(wc -l < $f) lines)\"; head -n 14 $f | cut -c1-200; } || echo \"=== $f missing in container\""
done
echo "=== try the torchrun line directly in foreground (node0, 60s cap):"
docker exec mccl_la bash -c "cd /mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/three_issues/common_root && BACKEND=mccl ORDER=p2p_first timeout 60 torchrun --nnodes 2 --node_rank 0 --nproc_per_node 1 --master_addr 10.121.32.16 --master_port 29971 probe_layerA.py 2>&1 | head -n 12 | cut -c1-200"
