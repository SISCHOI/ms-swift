"""Skip the dummy vision-tower forward that plain-text and audio batches pay for.

mcore_bridge's vision embedding path treats a batch with no images as "plain text" and then builds a
dummy 16x16 grid, runs the entire vision encoder on it, and adds `image_embeds.mean() * 0` to the
embeddings. Numerically that adds zero; computationally it runs the vision tower once per micro-batch.

A CPU stack sampler on the first stage caught this path at 36-44% of the training thread's samples
(through get_vision_interpolation_indices_and_weights). This fixture is audio plus text, so the vision
tower has nothing to do at all.

The patch returns the embeddings untouched when the batch carries no image or video tensors, and leaves
every other case to the stock implementation.

    QWEN_SKIP_DUMMY_VISION=1 (launcher knob SKIP_DUMMY_VISION=1)
"""
import os

_STATE = {"installed": False, "skipped": 0}


def _enabled():
    return os.environ.get("QWEN_SKIP_DUMMY_VISION", "0") == "1"


def install():
    if not _enabled() or _STATE["installed"]:
        return
    from mcore_bridge.model.mm_gpts import qwen3_vl

    original = qwen3_vl.Qwen3VL_Vit._get_inputs_embeds

    def patched(self, inputs_embeds, inputs, visual, hf_config):
        pixel_values = inputs.get("pixel_values")
        pixel_values_videos = inputs.get("pixel_values_videos")
        if pixel_values is None and pixel_values_videos is None:
            _STATE["skipped"] += 1
            if _STATE["skipped"] == 1:
                print(f"QWEN_SKIP_DUMMY_VISION rank {os.environ.get('RANK', '?')}: skipping the dummy "
                      f"vision forward for a batch with no images", flush=True)
            return {"inputs_embeds": inputs_embeds}
        return original(self, inputs_embeds, inputs, visual, hf_config)

    qwen3_vl.Qwen3VL_Vit._get_inputs_embeds = patched
    _STATE["installed"] = True
    print("QWEN_SKIP_DUMMY_VISION installed", flush=True)
