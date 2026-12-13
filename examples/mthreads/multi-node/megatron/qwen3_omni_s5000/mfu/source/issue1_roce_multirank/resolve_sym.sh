#!/bin/bash
# Resolve libmccl.so.2+0xe06c9 to a symbol: nearest dynamic symbol at or below the offset.
SO=/usr/local/musa/lib/libmccl.so.2
OFF=$((16#e06c9))
echo "offset=0xe06c9 ($OFF)"
echo "== nearest symbols (dynamic):"
nm -D --defined-only "$SO" | awk -v off=$OFF '$2 ~ /^[Tt]$/ { print }' | awk '{print $1, $3}' | sort | awk -v off=$OFF 'BEGIN{best=""} {v=strtonum("0x" $1); if (v<=off) {best=$0; bv=v}} END{print "  best=" best "  (+" off-bv " bytes into it)"}'
echo "== all T/t symbols within +-0x800 of the offset:"
nm -D --defined-only "$SO" | awk -v off=$OFF '$2 ~ /^[Tt]$/ { v=strtonum("0x" $1); d=off-v; if (d>=0 && d<0x800) print $1, $3, "+" d }' | sort | tail -n 12
echo "== any symbol containing 'topo' / 'Topo' / 'Detect':"
nm -D --defined-only "$SO" | awk '$2 ~ /^[Tt]$/ && ($3 ~ /topo|Topo|Detect|detect|graph|Graph|ib|Ib/) {print $1, $3}' | sort | awk -v off=$OFF '{v=strtonum("0x" $1); if (v<=off && off-v<0x4000) print "  " $0 "  (+" off-v ")"}' | tail -n 8
