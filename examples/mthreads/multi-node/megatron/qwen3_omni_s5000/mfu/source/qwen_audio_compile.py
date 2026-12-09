"""Compile the audio tower's forward.

Measured on the first pipeline stage: the audio tower's device time is about 4.7 s per step (events
nested inside it sum to 9.4 s over 2112 calls, and with the 33 hooked modules the real tower cost is
half that sum), against a 73 s step -- roughly 6.4%. That is larger than the 2.9% the R74 report
credits to its audio items combined, and the first stage's DRAM utilisation (95-97%) says the work
there is memory-bound, so removing intermediate materialisations should pay.

This wraps the tower's forward with torch.compile. Audio lengths can differ between samples, so the
compile is dynamic; the cache limit is raised so a few shapes do not force repeated recompiles.

    QWEN_AUDIO_COMPILE=1 (launcher knob AUDIO_COMPILE=1)
"""
import os

import torch

_STATE = {"installed": False}


def _enabled():
    return os.environ.get("QWEN_AUDIO_COMPILE", "0") == "1"


def _install_on_modules(trainer):
    hooked = 0
    for model in getattr(trainer, "unwrapped_models", []) or []:
        for name, module in model.named_modules():
            if type(module).__name__ != "Qwen3OmniMoeAudioEncoder":
                continue
            if getattr(module, "_qwen_compiled", False):
                continue
            module.forward = torch.compile(module.forward, dynamic=True)
            module._qwen_compiled = True
            hooked += 1
            print(f"QWEN_AUDIO_COMPILE: compiled {name}", flush=True)
    return hooked


def install():
    if not _enabled() or _STATE["installed"]:
        return
    from swift.megatron.trainers.base import BaseMegatronTrainer

    try:
        torch._dynamo.config.cache_size_limit = 64  # audio lengths vary between samples
    except Exception:  # noqa: BLE001
        pass

    original = BaseMegatronTrainer.run_train_step

    def run_train_step(self, train_data_iterator, val_data_iterator):
        if not _STATE["installed"]:
            if _install_on_modules(self):
                _STATE["installed"] = True
        return original(self, train_data_iterator, val_data_iterator)

    BaseMegatronTrainer.run_train_step = run_train_step
    print("QWEN_AUDIO_COMPILE installed", flush=True)
