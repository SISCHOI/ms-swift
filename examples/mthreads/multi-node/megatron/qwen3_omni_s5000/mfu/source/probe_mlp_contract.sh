#!/bin/bash
# How does TEGroupedMLP call its TE linear layers, and what does it expect back?
F=/home/Megatron-LM/megatron/core/transformer/moe/experts.py
grep -n -e "linear_fc1(" -e "linear_fc2(" -e "return_bias" -e "class TEGroupedMLP" "$F" | head -n 14 | cut -c1-190
echo "== forward body around the calls"
awk '/def forward\(self, hidden_states: torch.Tensor, tokens_per_expert\)/{f=1} f{print NR": "$0} f&&/return/{c++; if(c>0 && NR>0) {}}' "$F" | sed -n '1,40p' | cut -c1-170
