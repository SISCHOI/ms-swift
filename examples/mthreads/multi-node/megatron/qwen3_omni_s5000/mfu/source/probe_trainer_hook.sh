#!/bin/bash
# Where the trainer's train() begins, for a gc.freeze() hook at training start.
T=/usr/local/lib/python3.12/site-packages/swift/megatron/trainers
grep -n "^class " "$T"/base.py | head -n 6 | cut -c1-150
echo "== train() / run_train_step() definitions"
grep -n -e "def train(" -e "def run_train_step" -e "def train_step" "$T"/base.py | head -n 8 | cut -c1-150
echo "== which class the SFT pipeline instantiates"
grep -rn "Trainer(" /usr/local/lib/python3.12/site-packages/swift/megatron/pipelines/train/sft.py 2>/dev/null | head -n 5 | cut -c1-170
echo "== does anything already freeze gc?"
grep -rn "gc.freeze\|gc.disable\|set_threshold" /usr/local/lib/python3.12/site-packages/swift/megatron /home/Megatron-LM/megatron 2>/dev/null | head -n 6 | cut -c1-170
echo "== our sft_main install order"
grep -n "install" /mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/trials/r297_tokloss_final/project/scripts/sft_main.py | head -n 14 | cut -c1-140
