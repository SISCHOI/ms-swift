"""How much of a step is the audio tower?

The first pipeline stage carries the audio encoder plus 18 language layers, and its per-rank metrics
show DRAM at 95-97% (saturated) against 85% on the last stage -- so memory traffic there has
leverage. Before touching it, measure the tower's share of the step: hook the forward of every module
whose class name contains "AudioEncoder", accumulate device time with MUSA events, and print it after
each training step. Device events are used rather than wall time because the tower's work is queued
asynchronously alongside the rest.

    QWEN_AUDIO_TIMER=1 (launcher knob AUDIO_TIMER=1)
"""
import os

import torch

_STATE = {"modules": [], "installed": False, "steps": 0, "pending": []}


def _enabled():
    return os.environ.get("QWEN_AUDIO_TIMER", "0") == "1"


def _hook(module):
    original = module.forward

    def forward(*args, **kwargs):
        start = torch.musa.Event(enable_timing=True)
        end = torch.musa.Event(enable_timing=True)
        start.record()
        out = original(*args, **kwargs)
        end.record()
        _STATE["pending"].append((start, end))
        return out

    module.forward = forward


def _install_after_model_build(trainer):
    for model in getattr(trainer, "unwrapped_models", []) or []:
        for name, module in model.named_modules():
            if "AudioEncoder" in type(module).__name__:
                _hook(module)
                _STATE["modules"].append(f"{type(module).__name__}@{name}")
    print(f"QWEN_AUDIO_TIMER hooked {len(_STATE['modules'])} module(s): "
          f"{', '.join(_STATE['modules'][:3])}", flush=True)


def install():
    if not _enabled() or _STATE["installed"]:
        return
    from swift.megatron.trainers.base import BaseMegatronTrainer

    original = BaseMegatronTrainer.run_train_step

    def run_train_step(self, train_data_iterator, val_data_iterator):
        if not _STATE["modules"]:
            _install_after_model_build(self)
        _STATE["pending"].clear()
        out = original(self, train_data_iterator, val_data_iterator)
        torch.musa.synchronize()
        total_ms = 0.0
        for start, end in _STATE["pending"]:
            try:
                total_ms += start.elapsed_time(end)
            except Exception:  # noqa: BLE001
                pass
        _STATE["steps"] += 1
        calls = len(_STATE["pending"])
        print(f"QWEN_AUDIO_TIMER step {_STATE['steps']}: audio tower {total_ms / 1e3:.3f} s over "
              f"{calls} call(s)", flush=True)
        return out

    BaseMegatronTrainer.run_train_step = run_train_step
    _STATE["installed"] = True
    print("QWEN_AUDIO_TIMER installed", flush=True)
