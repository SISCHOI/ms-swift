#!/bin/bash
# Where attention is called and which layout copies surround it. The report removes six copies per
# backward (BHSD buffers) and one projection copy in the forward.
echo "== bridge attention modules"
grep -rn -e "def forward" -e "flash_attn\|DotProductAttention\|scaled_dot_product" \
    /usr/local/lib/python3.12/site-packages/mcore_bridge/model/modules/transformer_layer.py 2>/dev/null | head -n 10 | cut -c1-170
grep -rn -e "class .*Attention" /usr/local/lib/python3.12/site-packages/mcore_bridge/model/modules/*.py 2>/dev/null | head -n 8 | cut -c1-170
echo "== layout transposes / contiguous around attention in megatron core"
grep -rn -e "\.transpose(0, 1)" -e "\.contiguous()" -e "permute" \
    /home/Megatron-LM/megatron/core/transformer/dot_product_attention.py 2>/dev/null | head -n 12 | cut -c1-170
echo "== which attention backend the config selects"
grep -rn -e "attention_backend" -e "flash_attention_version" /usr/local/lib/python3.12/site-packages/mcore_bridge/config/model_config.py 2>/dev/null | head -n 8 | cut -c1-170
echo "== TE attention wrapper existence"
python3 -c "import transformer_engine.pytorch as te; print([n for n in dir(te) if 'Attention' in n][:6])" 2>&1 | tail -n 1
