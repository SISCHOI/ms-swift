#!/bin/bash
# Full forensic readout of the MUSA driver state on this host: what the loaded kernel module
# reports, what is installed, what the repo offers, and who changed it when (apt history records
# the command line and the downgrade/upgrade direction, which is what decides a dispute like
# "I am sure I reverted to 3.3.8").
echo "== host $(hostname)  now $(date '+%F %T')  booted $(uptime -s)  uptime $(uptime -p)"
echo "-- raw /proc/driver/musa/version (od so nothing is lost in transport)"
od -c /proc/driver/musa/version 2>/dev/null | head -n 3
echo "-- loaded kernel module"
lsmod 2>/dev/null | grep -i -e musa -e mthreads | head -n 5
for m in musa mthreads_musa; do
  v=$(cat /sys/module/$m/version 2>/dev/null); [ -n "$v" ] && echo "  /sys/module/$m/version = $v"
done
echo "-- module file on disk"
for ko in $(find /lib/modules/$(uname -r) -name "*musa*.ko*" 2>/dev/null | head -n 3); do
  echo "  $ko  mtime=$(stat -c %y "$ko" | cut -c1-19)  vermagic=$(modinfo -F vermagic "$ko" 2>/dev/null)"
  echo "  version in module: $(modinfo -F version "$ko" 2>/dev/null)"
done
echo "-- installed packages (all musa* names)"
dpkg -l 2>/dev/null | awk '/^ii/ && (tolower($2) ~ /musa|mthreads|mccl/) {print "  "$2" = "$3}' | head -n 12
echo "-- apt policy (installed vs candidate vs available versions)"
apt-cache policy musa 2>/dev/null | sed 's/^/  /' | head -n 12
echo "-- held packages"
apt-mark showhold 2>/dev/null | head -n 10
echo "-- apt/dpkg history entries mentioning musa (last 40 lines)"
grep -h -i -e musa /var/log/apt/history.log 2>/dev/null | tail -n 12 | cut -c1-200
grep -h -i "musa" /var/log/dpkg.log 2>/dev/null | grep -e upgrade -e downgrade -e install | tail -n 12 | cut -c1-160
echo "-- cached .deb files for musa"
ls -la /var/cache/apt/archives/*musa* 2>/dev/null | head -n 6
echo "-- driver load messages in dmesg"
dmesg 2>/dev/null | grep -i -e "musa" -e "mthreads" | head -n 6 | cut -c1-170
echo "-- stale 3.3.8 leftovers"
ls -d /usr/src/musa* /opt/musa* /usr/local/musa-3.3.8* 2>/dev/null | head -n 8
