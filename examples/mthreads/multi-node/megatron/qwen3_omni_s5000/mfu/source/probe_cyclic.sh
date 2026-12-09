#!/bin/bash
# Does swift already support a cyclic (never-ending) train iterator? Read the two functions.
T=/usr/local/lib/python3.12/site-packages/swift/megatron/trainers/base.py
echo "== _prepare_data_iterator"
sed -n '629,706p' "$T" | cut -c1-165
echo "== _prepare_dataloader"
sed -n '1039,1100p' "$T" | cut -c1-165
echo "== cyclic / repeat knobs in args"
grep -rn -e "use_origin_cyclic" -e "cyclic" -e "data_cyclic" /usr/local/lib/python3.12/site-packages/swift/megatron/arguments/*.py 2>/dev/null | head -n 10 | cut -c1-170
