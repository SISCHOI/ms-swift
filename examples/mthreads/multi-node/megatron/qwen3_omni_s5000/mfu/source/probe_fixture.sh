#!/bin/bash
# Fixture sizes (a step consumes 512 sequences, so the epoch length relative to that decides how
# often the sampler wraps) and the dataloader flags actually staged into a trial.
R=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
echo "== fixtures"
for d in "$R"/fixtures/*/; do
    printf '%-40s train=%s valid=%s\n' "$d" \
        "$(wc -l < "$d/train.jsonl" 2>/dev/null || echo -)" \
        "$(wc -l < "$d/valid.jsonl" 2>/dev/null || echo -)"
done
echo "== dataloader flags in a recently staged trial (if any survive)"
for t in "$R"/trials/r29*/; do
    [ -d "$t" ] || continue
    f="$t/project/scripts/run_train_megatron.sh"
    [ -f "$f" ] && { echo "--- $t"; grep -n -e "dataloader_num_workers" -e "dataloader_prefetch_factor" -e "dataloader_persistent_workers" "$f" | head -n 3; break; }
done
