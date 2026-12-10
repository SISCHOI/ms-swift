#!/bin/bash
# Report driver version, GPU state and image availability on a candidate host.
echo "host=$(hostname -s)"
V=$(mthreads-gmi --version 2>/dev/null | head -n 3 | tr '\n' ' ')
echo "mthreads-gmi --version: ${V:-unavailable}"
mthreads-gmi -q 2>/dev/null | grep -i -m 3 -e "driver version" -e "Version" | head -n 3
echo -n "gpu_free="; mthreads-gmi 2>/dev/null | grep -c "0MiB"
echo -n "ours="; docker ps --format '{{.Names}}' 2>/dev/null | grep -c -e 'musa-sft' -e 'mccl_p2p' || true
echo -n "nfs="; ls -d /mnt/his_test >/dev/null 2>&1 && echo yes || echo no
