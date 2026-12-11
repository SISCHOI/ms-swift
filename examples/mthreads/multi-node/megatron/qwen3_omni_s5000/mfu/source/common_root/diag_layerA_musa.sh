#!/bin/bash
# Why did layer A exit immediately? Show raw logs, torchrun presence, and run the probe's import alone.
echo "host=$(hostname) container=$(docker ps --format '{{.Names}}' | grep -c '^mccl_la$')"
for f in /tmp/la_p2p_first_1.n0.log /tmp/la_p2p_first_1.n1.log; do
  [ -f "$f" ] || continue
  echo "=== $f ($(wc -l < "$f") lines)"; head -n 12 "$f" | cut -c1-200
done
echo "=== probe visible in container:"; docker exec mccl_la ls -la /mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/three_issues/common_root/ 2>&1 | head -n 4
echo "=== torchrun in container: $(docker exec mccl_la bash -c 'command -v torchrun' 2>&1)"
echo "=== quick import test:"; docker exec mccl_la bash -c 'cd /mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/three_issues/common_root && BACKEND=mccl ORDER=p2p_first timeout 60 python3 -c "import probe_layerA; print(\"import ok\")"' 2>&1 | tail -n 4
