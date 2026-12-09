#!/bin/bash
# How MB_PER_RANK / micro-batch / global-batch are wired in the launcher and the staged scripts.
R=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
S=$R/source
echo "== launcher: MB_PER_RANK and batch env"
grep -n -e "MB_PER_RANK" -e "MICRO_BATCH" -e "GLOBAL_BATCH" -e "SEQ_PER_GPU" "$S/launch_pp.sh" | head -n 24 | cut -c1-170
echo "== container_sft.sh: what it exports"
grep -n -e "MICRO_BATCH\|GLOBAL_BATCH\|SEQ_PER_GPU\|TRAIN_ITERS\|DATA=" "$S/container_sft.sh" | head -n 16 | cut -c1-170
echo "== run_train_megatron: the flags"
grep -n -e "micro_batch_size" -e "global_batch_size" -e "num_microbatches" -e "seq_length" \
    "$S/run_train_megatron.sh" 2>/dev/null | head -n 10 | cut -c1-150
ls "$S" | grep -c run_train_megatron
