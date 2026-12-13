#!/bin/bash
# Disassemble around libmccl+0xe06c9: the return address of the failed canary check. Walk backwards
# to the function prologue, list calls in that function, and show the instructions right before the
# check so the buffer operation that overflows is visible.
SO=/usr/local/musa/lib/libmccl.so.2
OFF=$((16#e06c9))
echo "== section containing the offset:"
objdump -h "$SO" | awk '$2 ~ /^\./ {print $2, $4, $5}' | head -n 20
echo "== instructions around the canary failure (return addr = after the call):"
objdump -d --start-address=$((OFF-0x80)) --stop-address=$((OFF+0x10)) "$SO" | tail -n 40
echo "== find the function start: last 'endbr64'/'push %rbp' before the offset"
objdump -d --start-address=$((OFF-0x4000)) --stop-address=$OFF "$SO" | grep -n -E "endbr64|push +%rbp" | tail -n 3
echo "== calls made in the 0x700 bytes before the failure:"
objdump -d --start-address=$((OFF-0x700)) --stop-address=$OFF "$SO" | grep -E "call" | sed 's/^ *//' | tail -n 20
