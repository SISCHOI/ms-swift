#!/bin/bash
# Where the MoE routing weight is applied and the expert outputs are combined.
echo "== token_combine / unpermute / probs sites"
grep -rn "token_combine\|def unpermute\|local_probs\|routing_weights \*\|probs \*" \
    /usr/local/lib/python3.12/site-packages/mcore_bridge 2>/dev/null | head -n 14 | cut -c1-180
echo "== TE grouped mlp combine"
grep -rn "token_combine" /usr/local/lib/python3.12/site-packages/transformer_engine* 2>/dev/null | head -n 8 | cut -c1-170
echo "== our bridge MoE module names"
grep -rln "token_dispatch\|token_combine" /usr/local/lib/python3.12/site-packages/mcore_bridge /home/Megatron-LM/megatron 2>/dev/null | head -n 8
