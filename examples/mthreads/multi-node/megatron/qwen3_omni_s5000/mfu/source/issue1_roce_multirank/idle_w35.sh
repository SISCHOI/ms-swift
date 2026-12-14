#!/bin/bash
# GPU idleness on worker3503x: per-GPU memory from mthreads-gmi, plus what is using them.
echo "host=$(hostname) load=$(cut -d' ' -f1-3 /proc/loadavg)"
mthreads-gmi 2>/dev/null | grep -E '^[0-9]+ ' | awk '{printf "  gpu%s %s\n", $1, $NF}'
busy=$(mthreads-gmi 2>/dev/null | grep -E '^[0-9]+ ' | awk '$NF !~ /^[0-9]+MiB$/ {split($NF,a,"MiB"); if (a[1]+0 > 1000) c++} END{print c+0}')
echo "  busy_gpus(>1000MiB)=$busy"
echo "  containers:"; docker ps --format '{{.Names}} | {{.RunningFor}}' 2>/dev/null | grep -v '^k8s_' | head -n 6 | sed 's/^/    /'
