#!/bin/bash
# Is the per-micro-batch host-to-device transfer pinned and asynchronous?
echo "== swift data loader: pin_memory / non_blocking / .to(device)"
grep -rn -e "pin_memory" -e "non_blocking" /usr/local/lib/python3.12/site-packages/swift/megatron/ 2>/dev/null | head -n 14 | cut -c1-165
echo "== megatron data path"
grep -rn -e "pin_memory" -e "non_blocking" /home/Megatron-LM/megatron/core/datasets/ 2>/dev/null | head -n 8 | cut -c1-150
echo "== how the batch reaches the device"
grep -rn -e "to(device" -e "cuda()" -e "musa" /usr/local/lib/python3.12/site-packages/swift/megatron/trainers/base.py 2>/dev/null | head -n 8 | cut -c1-150
echo "== our own patch: what does the token-loss path copy?"
grep -n -e "cpu()" -e "to(device" -e "nonzero" -e "index" /repro/source/qwen_token_loss.py 2>/dev/null | head -n 12 | cut -c1-150
