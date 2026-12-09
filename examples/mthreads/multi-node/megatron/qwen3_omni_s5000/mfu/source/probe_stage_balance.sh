#!/bin/bash
# Which pipeline stage is the bottleneck? Compare SM/DRAM utilisation of a first-stage rank and a
# last-stage rank from the most recent six-step run's per-rank metrics.
R=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
D=$(ls -d "$R"/trials/r322_all6/project/results/*/ 2>/dev/null | head -n 1)
echo "dir=$D"
ls "$D" | head -n 6
python3 - "$D" <<'PY'
import json, os, sys
d = sys.argv[1]
rows = []
for name in sorted(os.listdir(d)):
    if not (name.startswith("metrics_rank") and name.endswith(".json")):
        continue
    rank = int(name[len("metrics_rank"):-len(".json")])
    data = json.load(open(os.path.join(d, name)))
    def pick(pattern):
        for key in data:
            if pattern in key:
                return key, data[key]
        return None, None
    _, sm = pick("sm")
    _, dram = pick("dram")
    rows.append((rank, sm, dram, data))
for rank, sm, dram, data in rows:
    keys = [k for k in data if not isinstance(data[k], dict)][:6]
    print(f"rank {rank:2d}: " + ", ".join(f"{k}={data[k]}" for k in keys)[:180])
PY
