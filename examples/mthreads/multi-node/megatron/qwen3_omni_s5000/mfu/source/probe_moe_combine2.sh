#!/bin/bash
# Where the expert outputs are combined and the routing weight applied.
echo "== bridge moe module"
grep -rn -e "class .*MoE" -e "token_combine\|unpermute\|probs" \
    /usr/local/lib/python3.12/site-packages/mcore_bridge/model/modules/*.py 2>/dev/null | head -n 14 | cut -c1-180
echo "== TE grouped mlp forward (routing weights?)"
python3 - <<'PY'
import transformer_engine.pytorch as te, inspect
mods = [n for n in dir(te) if "MLP" in n or "Grouped" in n]
print("TE modules:", mods[:8])
PY
echo "== megatron core moe token dispatcher combine"
grep -rn -e "def combine" -e "def unpermute" -e "probs" \
    /home/Megatron-LM/megatron/core/transformer/moe/moe_utils.py 2>/dev/null | head -n 12 | cut -c1-170
echo "== which MoE module the bridge uses"
grep -rn -e "SharedExpertMLP\|GroupedMLP\|TEGroupedMLP\|MoE" /usr/local/lib/python3.12/site-packages/mcore_bridge/model/modules/transformer_layer.py 2>/dev/null | head -n 10 | cut -c1-170
