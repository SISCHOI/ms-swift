#!/bin/bash
# Structure of the HF audio encoder: what runs per call, and which part to compile separately.
F=$(python3 - <<'PY'
import transformers, os, glob
base = os.path.dirname(transformers.__file__)
hits = glob.glob(os.path.join(base, "models", "*omni*", "modeling_*omni*.py"))
print("\n".join(hits))
PY
)
echo "== candidate files"; echo "$F"
for f in $F; do
    grep -n -e "class Qwen3OmniMoeAudioEncoder" -e "def forward" -e "self.conv" -e "self.layers" -e "self.proj" \
        -e "channels_last" -e "_prepare_attention_mask" -e "gelu\|GELU" "$f" 2>/dev/null \
        | sed -n '1,40p' | cut -c1-170
    echo "--- (file $f)"
done
