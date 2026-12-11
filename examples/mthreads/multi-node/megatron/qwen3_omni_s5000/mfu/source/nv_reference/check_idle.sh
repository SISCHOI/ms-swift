#!/bin/bash
# Idle check for the two H200 boxes. Prints one line per host; exit 0 only when BOTH are fully idle.
# Usage: bash check_idle.sh   (run from either host; uses the OTHER host too via the pair list below)
PAIR="${PAIR:-10.10.142.231,10.10.142.232}"
idle_all=1
for h in ${PAIR//,/ }; do
  if [ "$h" = "$(hostname -I 2>/dev/null | awk '{print $1}')" ] || [ "$h" = "127.0.0.1" ]; then
    out=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null)
    n=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>1000{c++} END{print c+0}')
  else
    out=$(ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=8 "$h" 'nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader; echo __N__$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk "\$1>1000{c++} END{print c+0}")' 2>/dev/null)
    n=$(echo "$out" | grep -o '__N__[0-9]*' | cut -d_ -f3); out=$(echo "$out" | grep -v '__N__')
  fi
  if [ "${n:-1}" -gt 0 ]; then idle_all=0; st=BUSY; else st=IDLE; fi
  echo "$h $st gpus_in_use=${n:-?} $(echo "$out" | awk -F, '{print $2}' | sort | uniq -c | tr -s ' ' | tr '\n' ';')"
done
[ "$idle_all" = 1 ] && echo "VERDICT: both idle, safe to run" || echo "VERDICT: NOT idle, do not run"
exit $(( 1 - idle_all ))
