#!/bin/bash
# Where is the training DataLoader built, and is pin_memory set?
echo "== DataLoader constructions in swift megatron"
grep -rn -e "DataLoader(" -e "dataloader" /usr/local/lib/python3.12/site-packages/swift/megatron/ 2>/dev/null | grep -i -e "loader(" -e "pin_memory" | head -n 12 | cut -c1-165
echo "== pin_memory anywhere in the training path"
grep -rn "pin_memory" /usr/local/lib/python3.12/site-packages/swift/megatron/trainers/ /usr/local/lib/python3.12/site-packages/swift/megatron/data*/ 2>/dev/null | head -n 10 | cut -c1-165
echo "== megatron data loader args"
grep -rn -e "pin_memory" -e "num_workers" /home/Megatron-LM/megatron/core/datasets/*.py 2>/dev/null | head -n 8 | cut -c1-150
echo "== the data iterator our prefetch wraps"
grep -rn -e "def cyclic_iter" -e "megatron_iterator" -e "train_valid_test" /usr/local/lib/python3.12/site-packages/swift/megatron/trainers/base.py /usr/local/lib/python3.12/site-packages/swift/megatron/trainers/utils.py 2>/dev/null | head -n 10 | cut -c1-160
