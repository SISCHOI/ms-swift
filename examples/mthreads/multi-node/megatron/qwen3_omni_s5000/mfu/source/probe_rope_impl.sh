#!/bin/bash
# The rope implementation in this image and the model's real shapes.
R=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
echo "== model dirs"
ls -d "$R"/models/*/ 2>/dev/null | head -n 5
for c in "$R"/models/*/config.json; do
    [ -f "$c" ] || continue
    echo "--- $c"
    python3 - "$c" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
tc = c.get("text_config", c)
keys = ("hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim", "num_hidden_layers",
        "mrope_section", "rope_scaling", "vocab_size", "num_experts", "moe_intermediate_size")
print("  " + ", ".join(f"{k}={tc[k]}" for k in keys if k in tc))
PY
done
echo "== megatron rope_utils: the rotation itself"
sed -n '1,80p' /home/Megatron-LM/megatron/core/models/common/embeddings/rope_utils.py | grep -n -e "def " -e "roll" -e "cat" -e "chunk" -e "interleaved" | head -n 20 | cut -c1-160
echo "== the function body used for non-interleaved"
awk '/^def apply_rotary_pos_emb/,/^def [a-z_]+\(/' /home/Megatron-LM/megatron/core/models/common/embeddings/rope_utils.py | head -n 70 | cut -c1-150
