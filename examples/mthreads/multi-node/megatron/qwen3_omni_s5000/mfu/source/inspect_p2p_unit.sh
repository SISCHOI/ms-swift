#!/bin/bash
# First failures of a p2p-unit configuration, both nodes, from the NFS logs.
#   bash inspect_p2p_unit.sh <tag>
D=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/collect/p2p_unit_${1:?tag}
for r in 0 1; do
  f="$D/node$r.log"
  echo "===== node$r ($(wc -l < "$f" 2>/dev/null || echo missing) lines)"
  grep -a -n -e "raised the following" -e "unhandled system error" -e "invalid usage" \
      -e "stack smashing" -e "out of memory" -e "Traceback (most recent call last)" \
      -e "Error:" -e "FAILED" "$f" 2>/dev/null | head -n 5 | cut -c1-230
  echo "--- 8 lines before the first 'raised the following'"
  awk '/raised the following/{print NR}' "$f" 2>/dev/null | head -n 1 | while read -r n; do
    [ -n "$n" ] && sed -n "$((n>8 ? n-8 : 1)),$((n+1))p" "$f" | cut -c1-230
  done
  echo "--- tail"
  tail -n 6 "$f" 2>/dev/null | cut -c1-210
done
