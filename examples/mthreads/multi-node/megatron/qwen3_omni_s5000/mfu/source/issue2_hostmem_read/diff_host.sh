#!/bin/bash
# What is different about THIS host vs its same-model, same-driver siblings? Print the software state
# that could plausibly change how muMemAllocHost's pages behave for the CPU: kernel module params,
# mtgpu module version/build, MUSA runtime files, IOMMU setting, memory zone info, THP, and anything
# in dmesg from mtgpu at load time.
echo "host=$(hostname)"
echo "=== kernel: $(uname -r)  cmd: $(cat /proc/cmdline | tr ' ' '\n' | grep -iE 'iommu|huge|mem|numa|musa|mtgpu|pci' | tr '\n' ' ')"
echo "=== mtgpu module:"
modinfo mtgpu 2>/dev/null | grep -E '^(version|filename|srcversion|vermagic)' | sed 's/^/  /'
echo "  params:"; for p in /sys/module/mtgpu/parameters/*; do [ -f "$p" ] && echo "    $(basename $p)=$(cat $p 2>/dev/null | head -c 80)"; done 2>/dev/null | head -n 30
echo "=== musa userspace:"
ls -la /usr/local/musa/lib/libmusa.so.1 /usr/local/musa/lib/libmccl.so.2 2>/dev/null | awk '{print "  "$5, $6, $7, $8, $9}'
cat /usr/local/musa/version 2>/dev/null | head -n 3 | sed 's/^/  version: /'
echo "=== memory zones / MUSA reserved:"
grep -iE 'musa|mtgpu|cma|reserved' /proc/meminfo | sed 's/^/  /'
ls /proc/musa* /sys/musa* /dev/musa* 2>/dev/null | head -n 8 | sed 's/^/  /'
echo "=== dmesg mtgpu (load-time messages):"
dmesg 2>/dev/null | grep -iE 'mtgpu|musa' | grep -iE 'reserv|alloc|mem|cma|iommu|version|load|param' | tail -n 12 | cut -c1-140 | sed 's/^/  /'
echo "=== NUMA / memory:"
lscpu 2>/dev/null | grep -E 'NUMA node\(|NUMA node[0-9]' | sed 's/^/  /'
echo "=== IOMMU:"; cat /sys/kernel/iommu_groups/0/type 2>/dev/null || echo "  (no iommu groups)"; dmesg 2>/dev/null | grep -i iommu | tail -n 3 | cut -c1-120 | sed 's/^/  /'
echo "=== THP: $(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null)"
echo "=== running non-k8s containers / GPU procs:"; docker ps --format '{{.Names}}' 2>/dev/null | grep -v '^k8s_' | head -n 5 | sed 's/^/  /'; nvidia-smi >/dev/null 2>&1; mthreads-gmi 2>/dev/null | grep -E '^[0-9] ' | awk '{print "  gpu"$1, $NF}' | head -n 8
