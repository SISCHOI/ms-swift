#!/bin/bash
# Identify the faulting function precisely: its start, the strings it references (format strings and
# log prefix pieces), and the TLS variable it reads. Those reveal what is being formatted into the
# stack buffer that overflows.
SO=/usr/local/musa/lib/libmccl.so.2
echo "== strings referenced by the function's LEAs (rodata 0x160000..0x168fff):"
for a in 16896e 16043e 1681e7 1680f8 1681a0; do
  printf "  0x%s: " "$a"; objdump -s --start-address=$((16#$a)) --stop-address=$((16#$a+0x60)) "$SO" | tail -n +5 | awk '{ $1=""; $2=""; print }' | tr -d '\n' | sed 's/  */ /g' | cut -c1-110; echo
done
echo "== all rodata strings near 0x168000-0x168fff (log-related):"
objdump -s --start-address=0x168000 --stop-address=0x168fff "$SO" | tail -n +5 | awk '{ $1=""; $2=""; print }' | tr -d '\n' | sed 's/  */ /g' | fold -w 160 | head -n 12
echo "== the TLS symbol at 0x86cf5e8 (from the __tls_get_addr LEA):"
nm -D "$SO" | awk '$1 ~ /^00000000000?86cf5/ || $1 ~ /^86cf5/ {print}' | head -n 3
readelf -sW "$SO" | awk '$2 ~ /^00000000086cf5/ {print}' | head -n 3
echo "== function start: find the first 'endbr64' or 'push %rbp' at or after 0xddf82 up to e06c4"
objdump -d --start-address=0xddf82 --stop-address=0xe06c9 "$SO" | grep -E "endbr64|push +%rbp" | tail -n 2
objdump -d --start-address=0xde400 --stop-address=0xe06c9 "$SO" | grep -E "^\s*[0-9a-f]+:.*(sub +\\\$0x[0-9a-f]+,%rsp)" | head -n 3
echo "== stack frame size of the faulting function (sub $N,%rsp near its start):"
objdump -d --start-address=0xde480 --stop-address=0xde500 "$SO" | grep -E "sub|push" | head -n 6
