#!/bin/bash
# How is the audio encoder's attention implemented (mask layout, window, chunking)?
F=/usr/local/lib/python3.12/site-packages/transformers/models/qwen3_omni_moe/modeling_qwen3_omni_moe.py
[ -f "$F" ] || F=$(python3 -c "import transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe as m; print(m.__file__)" 2>/dev/null)
echo "file=$F"
grep -n -e "class Qwen3OmniMoeAudioAttention" -e "def forward" -e "_attn_implementation" -e "eager_attention_forward" -e "n_window" -e "attention_mask" -e "torch.split" -e "scaled_dot_product" "$F" | sed -n '1,60p' | cut -c1-165
