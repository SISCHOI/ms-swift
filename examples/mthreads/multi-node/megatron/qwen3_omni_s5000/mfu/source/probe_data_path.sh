#!/bin/bash
# The data path of this recipe: how many samples the fixture has, how the sampler/iterator is built,
# and whether the iterator stops at an epoch boundary (which is what starves the prefetch queue).
R=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
echo "== fixture size"
wc -l "$R/fixtures/qwen/train.jsonl" 2>/dev/null
python3 - <<'PY'
import json
p = "/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/fixtures/qwen/train.jsonl"
n = sum(1 for _ in open(p))
print("train.jsonl lines:", n)
try:
    m = json.load(open("/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/fixtures/qwen/manifest.json"))
    print("manifest keys:", list(m)[:8])
except Exception as e:
    print("manifest:", e)
PY
echo "== dataloader construction in swift/megatron"
grep -rn -e "class .*DataLoader" -e "def get_dataloader" -e "dataloader_num_workers" -e "persistent_workers" \
    /usr/local/lib/python3.12/site-packages/swift/megatron/trainers/*.py 2>/dev/null | head -n 12 | cut -c1-180
echo "== sampler / iterator next()"
grep -rn -e "def __next__" -e "class .*Sampler" -e "class .*Iterator" \
    /usr/local/lib/python3.12/site-packages/swift/megatron/trainers/*.py 2>/dev/null | head -n 12 | cut -c1-180
echo "== how many micro-batches per epoch here: GBS 512 with MBS 1 => 512 samples per step"
grep -n -e "train_iters" -e "micro_batch_size" -e "global_batch_size" \
    /mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/trials/r298_gc/project/scripts/run_train_megatron.sh 2>/dev/null | head -n 6 | cut -c1-140
