#!/bin/bash
# The audio tower: conv stack, layout, and where GELU is applied.
echo "== omni audio encoder modules"
grep -rn -e "class .*Audio" -e "conv" /usr/local/lib/python3.12/site-packages/mcore_bridge/model/mm_gpts/qwen3_omni.py 2>/dev/null | head -n 16 | cut -c1-180
echo "== audio conv/attention implementation files"
grep -rln -e "class Qwen2_5OmniAudio" -e "AudioEncoder" /usr/local/lib/python3.12/site-packages/mcore_bridge 2>/dev/null | head -n 6
echo "== channels_last usage anywhere in the bridge"
grep -rn "channels_last" /usr/local/lib/python3.12/site-packages/mcore_bridge 2>/dev/null | head -n 6 | cut -c1-170
echo "== how the audio tower is built (transformers?)"
grep -rn -e "Qwen2_5OmniAudioEncoder" -e "audio_tower" -e "from transformers" /usr/local/lib/python3.12/site-packages/mcore_bridge/model/mm_gpts/qwen3_omni.py 2>/dev/null | head -n 10 | cut -c1-180
