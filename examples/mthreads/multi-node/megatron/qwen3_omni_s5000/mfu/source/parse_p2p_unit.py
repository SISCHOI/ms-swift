"""Parse the QWEN_P2P_UNIT JSON lines of a trial log into a per-rank table and medians."""

import json
import re
import statistics
import sys

import glob
import os

ROOT = "/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/trials"
trial = sys.argv[1] if len(sys.argv) > 1 and "/" not in sys.argv[1] else None
if trial:
    hits = sorted(glob.glob(os.path.join(ROOT, trial, "project/logs/*/train.node0.log")))
    if not hits:
        raise SystemExit("no log for trial " + trial)
    path = hits[0]
else:
    path = sys.argv[1]
print("log:", path)
mccl32, tcp32, mccl8, tcp8 = [], [], [], []
for line in open(path, errors="replace"):
    i = line.find("QWEN_P2P_UNIT {")
    if i < 0:
        continue
    try:
        d = json.loads(line[i + len("QWEN_P2P_UNIT "):].strip())
    except Exception:
        continue
    if "rank" not in d:
        continue
    def med(key):
        v = d.get(key) or {}
        return v.get("median_ms")
    row = [d["rank"], med("mccl_32MiB"), med("tcp_32MiB"), med("mccl_8MiB"), med("tcp_8MiB")]
    print("rank %2s  mccl32 %8.2f  tcp32 %8.2f  mccl8 %8.2f  tcp8 %8.2f" % tuple(
        x if isinstance(x, (int, float)) else float("nan") for x in row))
    for lst, v in ((mccl32, row[1]), (tcp32, row[2]), (mccl8, row[3]), (tcp8, row[4])):
        if isinstance(v, (int, float)) and v == v:
            lst.append(v)

for name, lst in (("mccl 32MiB", mccl32), ("tcp 32MiB", tcp32), ("mccl 8MiB", mccl8), ("tcp 8MiB", tcp8)):
    if lst:
        print(f"median of medians {name}: {statistics.median(lst):.2f} ms  (n={len(lst)}, "
              f"min {min(lst):.2f}, max {max(lst):.2f})")
