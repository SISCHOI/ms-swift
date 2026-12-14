#!/bin/bash
# Targeted: what did mtgpu reserve at load, and is the slow host's driver actually the same build?
# Also: is the slow host's GPU *idle* state the variable? (slow host = idle GPUs; fast hosts = busy GPUs)
echo "host=$(hostname)  load=$(cut -d' ' -f1 /proc/loadavg)"
echo "=== mtgpu.ko md5 / size / mtime:"
ls -la /lib/modules/$(uname -r)/updates/dkms/mtgpu.ko 2>/dev/null | awk '{print "  "$5, $6, $7, $8}'
md5sum /lib/modules/$(uname -r)/updates/dkms/mtgpu.ko 2>/dev/null | awk '{print "  md5 "$1}'
echo "=== libmusa / libMCCL on host:"
for f in /usr/local/musa/lib/libmusa.so.1 /usr/local/musa/lib/libmccl.so.2; do [ -e "$f" ] && echo "  $(ls -la $f | awk '{print $5, $6, $7, $8}') $(readlink -f $f)"; done
ls /usr/local/musa/ 2>/dev/null | head -n 5 | tr '\n' ' '; echo
echo "=== MUSA SDK version files:"; cat /usr/local/musa/version 2>/dev/null; cat /usr/local/musa/.info 2>/dev/null | head -n 3; ls /usr/local/musa/include/musa_runtime_api.h 2>/dev/null >/dev/null && grep -m1 -E 'define MUSA_VERSION|CUDART_VERSION' /usr/local/musa/include/musa_runtime_api.h 2>/dev/null | sed 's/^/  /'
echo "=== dmesg (mtgpu/musa/cma/reserved), last 15:"
dmesg -T 2>/dev/null | grep -iE 'mtgpu|musa|cma:|Reserved|reserv' | tail -n 15 | cut -c1-150 | sed 's/^/  /'
echo "=== /proc/meminfo CMA/HugePages:"; grep -iE 'Cma|HugePages_Total|MemTotal' /proc/meminfo | sed 's/^/  /'
echo "=== /sys/kernel/debug/ (if readable) mtgpu:"; ls /sys/kernel/debug/ 2>/dev/null | grep -iE 'musa|mtgpu|drm' | sed 's/^/  /'
echo "=== GPU idle/busy pattern:"; mthreads-gmi 2>/dev/null | grep -E '^[0-9] ' | awk '{printf "  gpu%s=%s ", $1, $NF} END{print ""}'
