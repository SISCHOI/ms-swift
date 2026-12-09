#!/bin/bash
# Health readout for the four S5000 workers: ECC, XID/driver errors, temperature, clocks, link
# state, uptime and load. Run on each node; compare the pairs we actually train on (.16/.17)
# against the other pair (.21/.23) to tell "this machine is sick" from "the stack is flaky".
echo "== host $(hostname) $(date +%H:%M:%S)"
echo "uptime: $(uptime | sed 's/^ *//')"
echo "kernel: $(uname -r)  driver: $(cat /proc/driver/musa/version 2>/dev/null || echo '?')"
echo "-- ECC / XID / remap (mthreads-gmi -q)"
mthreads-gmi -q 2>/dev/null | grep -i -e "ecc mode" -e "volatile" -e "aggregate" -e "xid" -e "remapp" -e "row remap" -e "uncorrectable" | head -n 24 | sed 's/^ *//' | cut -c1-110
echo "-- per-GPU temp / power / clock / link"
mthreads-gmi -q -d TEMPERATURE 2>/dev/null | grep -E "GPU Current Temp|GPU Max Operating|Shutdown" | head -n 16 | sed 's/^ *//' | cut -c1-80
mthreads-gmi -q -d CLOCK 2>/dev/null | grep -E "Graphics|SM|Memory" | head -n 16 | sed 's/^ *//' | cut -c1-90
mthreads-gmi -q -d POWER 2>/dev/null | grep -E "Power Draw|Power Limit|Default Power" | head -n 16 | sed 's/^ *//' | cut -c1-90
mthreads-gmi 2>/dev/null | grep -E "^[0-9]+ " | awk -F'|' '{print $3}' | sed 's/^ *//' | head -n 8 | tr '\n' ',' ; echo " <- utilization 8 GPUs"
echo "-- driver / kernel messages mentioning musa/mthreads/xid (last 10)"
dmesg 2>/dev/null | grep -i -e mthreads -e musa -e xid -e "fallen off" | tail -n 10 | cut -c1-150
echo "-- 400G / bond link state"
for i in $(ls /sys/class/net | grep -E "^ens(1[1-8])np0$|^bond0$" | sort); do
  sp=$(cat /sys/class/net/$i/speed 2>/dev/null); op=$(cat /sys/class/net/$i/operstate 2>/dev/null)
  er=$(cat /sys/class/net/$i/statistics/rx_errors 2>/dev/null); dr=$(cat /sys/class/net/$i/statistics/rx_dropped 2>/dev/null)
  echo "  $i state=$op speed=${sp:-?}Mb rx_errors=${er:-?} rx_dropped=${dr:-?}"
done
echo "-- processes on GPU (should be none when idle)"
mthreads-gmi 2>/dev/null | grep -E "^[0-9]+ +[0-9]+" | awk '{print $2}' | sort -u | wc -l
