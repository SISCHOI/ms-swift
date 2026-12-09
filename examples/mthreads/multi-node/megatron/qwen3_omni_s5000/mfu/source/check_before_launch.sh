#!/bin/bash
# Did the earlier 3.3.8 runs start on idle GPUs? The launcher stores a gmi snapshot per node
# before it launches (before_launch.node<N>.gmi), so this is a self-recorded provenance check.
R=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
for t in "$@"; do
  echo "=== $t"
  for f in $R/trials/$t/before_launch.node0.gmi $R/trials/$t/before_launch.node1.gmi; do
    [ -f "$f" ] || { echo "  $(basename $f): missing"; continue; }
    echo "  $(basename $f):"
    grep -E '^[0-9]+ ' "$f" 2>/dev/null | awk -F'|' '{printf "    gpu %s util %s mem %s\n", $1, $3, $4}' | head -n 8
    echo "    (lines total $(wc -l < "$f"))"
  done
done
