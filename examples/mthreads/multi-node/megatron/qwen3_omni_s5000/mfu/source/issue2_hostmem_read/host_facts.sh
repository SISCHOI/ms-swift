#!/bin/bash
# What differs between a reproducing 3.3.8 host and a non-reproducing one? Print the hardware/firmware/
# kernel facts that could plausibly change how the driver maps host memory.
echo "host=$(hostname)"
echo "kernel=$(uname -r)"
echo "musa_driver=$(cat /sys/musa/version 2>/dev/null || mthreads-gmi 2>/dev/null | grep -i 'driver version' | head -n1 | awk '{print $NF}')"
echo "bios=$(cat /sys/class/dmi/id/bios_version 2>/dev/null) $(cat /sys/class/dmi/id/bios_date 2>/dev/null)"
echo "board=$(cat /sys/class/dmi/id/product_name 2>/dev/null)"
echo "cpu=$(lscpu 2>/dev/null | grep 'Model name' | head -n1 | cut -d: -f2 | xargs)"
echo "numa_nodes=$(lscpu 2>/dev/null | grep 'NUMA node(s)' | awk '{print $NF}')  numa_balancing=$(cat /proc/sys/kernel/numa_balancing 2>/dev/null)"
echo "iommu=$(cat /sys/kernel/iommu_groups/0/type 2>/dev/null || echo none)  intel_iommu_cmdline=$(cat /proc/cmdline | tr ' ' '\n' | grep -i iommu | tr '\n' ' ')"
echo "hugepage_thp=$(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null)"
echo "musa_mem_params:"; ls /sys/musa/ 2>/dev/null | head -n 20 | tr '\n' ' '; echo
for f in /sys/musa/*/parameters/* /sys/module/musa*/parameters/*; do [ -f "$f" ] && echo "  $f = $(cat $f 2>/dev/null | head -c 60)"; done 2>/dev/null | head -n 24
echo "pci gpu0: $(lspci -s 03:00.0 -vv 2>/dev/null | grep -E 'Kernel driver in use|Kernel modules' | xargs)"
echo "gpu0 link: $(lspci -s 03:00.0 2>/dev/null | grep -oE 'LnkSta:\s+Speed [^,]+, Width [^ ]+' | xargs)"
