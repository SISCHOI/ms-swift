#!/bin/bash
# Is the dataloader re-creating its workers at epoch boundaries? That is the mechanism the report's
# prefetch item fixes, and it is a different knob from the worker count.
A=/usr/local/lib/python3.12/site-packages/swift/megatron/arguments/megatron_args.py
echo "== persistent workers flag and default"
grep -rn -e "dataloader_persistent_workers" -e "dataloader_prefetch_factor" -e "dataloader_num_workers" \
    "$A" /usr/local/lib/python3.12/site-packages/swift/megatron/trainers/base.py \
    /usr/local/lib/python3.12/site-packages/swift/megatron/trainers/utils.py 2>/dev/null | head -n 12 | cut -c1-190
echo "== megatron arguments accepted"
grep -rn -e "dataloader-persistent-workers" -e "dataloader-prefetch-factor" /home/Megatron-LM/megatron/training/arguments.py 2>/dev/null | head -n 6 | cut -c1-170
echo "== how the iterator is built (epoch wrap)"
grep -rn -e "def build_train_valid_test_data_iterators" -e "_next_epoch" -e "persistent_workers" \
    /home/Megatron-LM/megatron/training/training.py 2>/dev/null | head -n 8 | cut -c1-170
