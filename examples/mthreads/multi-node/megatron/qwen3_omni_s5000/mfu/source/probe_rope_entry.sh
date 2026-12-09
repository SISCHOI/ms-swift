#!/bin/bash
# Which rope function does the Qwen3-Omni language model actually call, and how often per pass?
echo "== bridge imports of rope"
grep -rn "apply_rotary_pos_emb\|apply_rotary_emb\|rope_utils" /usr/local/lib/python3.12/site-packages/mcore_bridge 2>/dev/null | head -n 12 | cut -c1-180
echo "== megatron rope entry points"
grep -n "^def \|^    def " /home/Megatron-LM/megatron/core/models/common/embeddings/rope_utils.py | head -n 12 | cut -c1-150
echo "== who calls apply_rotary_pos_emb in megatron attention"
grep -rn "apply_rotary_pos_emb(" /home/Megatron-LM/megatron/core/transformer/attention.py 2>/dev/null | head -n 6 | cut -c1-170
echo "== does the bridge implement its own rotary for qwen?"
grep -rn -e "def apply_rotary" -e "rotate_half" /usr/local/lib/python3.12/site-packages/mcore_bridge/model/gpts/*.py 2>/dev/null | head -n 8 | cut -c1-170
