#!/bin/bash
# Read the audio attention forward and the chunk mask construction.
F=/usr/local/lib/python3.12/site-packages/transformers/models/qwen3_omni_moe/modeling_qwen3_omni_moe.py
sed -n '536,610p' "$F" | cut -c1-165
echo "===== mask construction"
sed -n '689,760p' "$F" | cut -c1-165
