#!/bin/bash
# The rotary path this model actually takes: config shapes, and which function applies the rotation.
R=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
C=$R/models/Qwen3-Omni-30B-A3B-Instruct/config.json
python3 - "$C" <<'PY'
import json, sys
try:
    c = json.load(open(sys.argv[1]))
except Exception as e:
    print("config unreadable:", e); raise SystemExit
tc = c.get("text_config", c)
for k in ("hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim", "num_hidden_layers",
          "mrope_section", "rope_scaling", "position_embedding_type", "vocab_size", "num_experts", "moe_intermediate_size"):
    if k in tc:
        print(f"  {k} = {tc[k]}")
PY
echo "== rope application in the bridge / megatron"
grep -rn "apply_rotary_pos_emb\|rotate_half\|def apply_rotary" /usr/local/lib/python3.12/site-packages/mcore_bridge 2>/dev/null | head -n 8 | cut -c1-180
grep -rn "def apply_rotary_pos_emb\|def _rotate_half\|def rotate_half" /home/Megatron-LM/megatron/core/models/common/embeddings/rotary_pos_embedding.py 2>/dev/null | head -n 6 | cut -c1-150
echo "== is a fused rope available (TE / mcore rotary_fusion)?"
grep -rn "apply_rotary_fusion\|rotary_fusion\|fused_rotary" /home/Megatron-LM/megatron/core/models/common/embeddings/rotary_pos_embedding.py 2>/dev/null | head -n 6 | cut -c1-170
