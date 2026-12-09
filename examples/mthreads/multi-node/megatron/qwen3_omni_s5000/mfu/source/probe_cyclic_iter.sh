#!/bin/bash
# How does cyclic_iter cross an epoch boundary -- re-iterate the same loader, or rebuild it?
T=/usr/local/lib/python3.12/site-packages/swift/megatron
echo "== cyclic_iter definition"
grep -rn -A30 "def cyclic_iter" "$T/trainers/base.py" 2>/dev/null | head -n 40 | cut -c1-170
echo "== call sites of cyclic_iter / use_origin_cyclic"
grep -rn "cyclic_iter\|use_origin_cyclic" "$T" 2>/dev/null | head -n 12 | cut -c1-170
