#!/bin/bash
R=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
echo "== node0 driver log tails"
for s in A B; do echo "--- /tmp/dc_node0_$s.log"; tail -n 6 /tmp/dc_node0_$s.log 2>/dev/null | cut -c1-180; done
echo "== collect dirs"
for d in probe_mccl32_dc_A_p8 probe_mccl32_dc_B_p1; do
  f="$R/collect/$d/node0.log"
  echo "--- $d: exists=$([ -f "$f" ] && echo y || echo n) smash=$(grep -a -c 'stack smashing' "$f" 2>/dev/null)"
  grep -a -h 'PROBE_RESULT' "$f" 2>/dev/null | head -2 | cut -c1-200
  grep -a -h -e 'Using network' "$f" 2>/dev/null | head -1 | cut -c1-120
done
echo "== containers still running"
docker ps --format '{{.Names}} {{.Status}}' | grep -v k8s_ | head -5
echo "== gpus busy"
mthreads-gmi | grep -c -v '0MiB(81920MiB)'
