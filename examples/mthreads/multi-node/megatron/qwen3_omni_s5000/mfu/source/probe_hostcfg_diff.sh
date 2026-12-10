#!/bin/bash
# Host-level configuration that could plausibly change how the driver maps host-pinned memory.
# Run on a 3.3.8 host and a 3.3.10 host and diff the output: if everything matches except the
# driver package, the version is the variable; if something differs, that is the config suspect.
echo "== host $(hostname)  driver=$(cat /proc/driver/musa/version | sed s/package.version:// | tr -d '\n')"
echo "-- kernel cmdline"
cat /proc/cmdline
echo "-- modprobe.d entries mentioning musa/mtgpu/mthreads"
grep -r -l -i -e musa -e mtgpu -e mthreads /etc/modprobe.d/ 2>/dev/null | while read -r f; do echo "  [$f]"; sed 's/^/    /' "$f" | head -n 12; done
echo "-- loaded mtgpu parameters"
for p in /sys/module/mtgpu/parameters/*; do [ -e "$p" ] && echo "  $(basename $p) = $(cat "$p" 2>/dev/null)"; done
echo "-- driver config files"
for f in /etc/mtparams /etc/musa.ini /etc/musa.conf /etc/mthreads/*.conf; do [ -e "$f" ] && { echo "  [$f]"; head -n 8 "$f" | sed 's/^/    /'; }; done
echo "-- hugepages"
grep -i -e HugePages_Total -e Hugepagesize -e HugePages_Free /proc/meminfo
echo "-- iommu"
dmesg 2>/dev/null | grep -i -e "DMAR" -e "IOMMU" | head -n 4 | cut -c1-140
ls /sys/class/iommu 2>/dev/null | head -n 3
echo "-- driver package files (first 12) + version"
dpkg -L musa 2>/dev/null | head -n 12
echo "-- mlocked/limit defaults"
grep -e "Max locked memory" /proc/self/limits
echo "-- pinned-related kernel knobs"
cat /proc/sys/vm/overcommit_memory /proc/sys/vm/nr_hugepages 2>/dev/null | tr '\n' ' '; echo
echo "-- dmesg musa/mtgpu boot lines"
dmesg 2>/dev/null | grep -i -e mtgpu -e musa | head -n 6 | cut -c1-150
