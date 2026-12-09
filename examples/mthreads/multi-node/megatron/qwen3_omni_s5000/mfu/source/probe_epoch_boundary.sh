#!/bin/bash
# What happens at the epoch boundary: who catches StopIteration and what gets rebuilt?
T=/home/Megatron-LM/megatron/training/training.py
echo "== StopIteration in the training loop"
grep -rn "StopIteration" /home/Megatron-LM/megatron/training/training.py /home/Megatron-LM/megatron/core/pipeline_parallel/*.py 2>/dev/null | head -n 12 | cut -c1-170
echo "== the iterator builder signature and its dataloader creation"
grep -rn -e "def build_train_valid_test_data_iterators" -e "def build_train_valid_test_data_loader" -e "_next_data_iterator" "$T" 2>/dev/null | head -n 8 | cut -c1-170
echo "== how swift supplies the dataset (train_dataloader or dataset)"
grep -rn -e "build_train_valid_test_data_iterators" -e "train_dataset" /usr/local/lib/python3.12/site-packages/swift/megatron/trainers/base.py 2>/dev/null | head -n 10 | cut -c1-170
