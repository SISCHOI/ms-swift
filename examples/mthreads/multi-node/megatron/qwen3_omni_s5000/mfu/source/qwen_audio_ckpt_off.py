"""Trade a little memory for less recompute in the audio tower.

Turning the audio tower's gradient checkpointing off entirely OOMs the first stage (77.55 of 79.92 GiB
allocated, then a 180 MiB request with 53 MiB free), yet the tower's forward runs twice under
checkpointing and costs about 4.7 s per step. This disables checkpointing only for the last N encoder
layers, so the saved activations cost a fraction of the full tower while the recompute saved is
proportional to N.

Layer objects expose `gradient_checkpointing`, which their __call__ consults when training, so flipping it
per layer after the model is built is enough.

    QWEN_AUDIO_CKPT_OFF_LAYERS=N (launcher knob AUDIO_CKPT_OFF=N), default 0 = keep the stock behaviour.
"""
import os

_STATE = {"installed": False}


def _enabled():
    try:
        return int(os.environ.get("QWEN_AUDIO_CKPT_OFF_LAYERS", "0")) > 0
    except ValueError:
        return False


def _count():
    try:
        return max(0, int(os.environ.get("QWEN_AUDIO_CKPT_OFF_LAYERS", "0")))
    except ValueError:
        return 0


def _find_audio_towers(model):
    towers = []
    for _, module in model.named_modules():
        layers = getattr(module, "layers", None)
        if layers is None or not hasattr(layers, "__len__"):
            continue
        # The audio encoder is the module whose layers expose gradient_checkpointing and whose class
        # name says audio; this avoids touching the language stack's layers.
        if "Audio" in type(module).__name__:
            towers.append(module)
    return towers


def _apply(model, keep_off):
    total = 0
    for tower in _find_audio_towers(model):
        layers = list(tower.layers)
        for layer in layers[-keep_off:]:
            if getattr(layer, "gradient_checkpointing", False):
                layer.gradient_checkpointing = False
                total += 1
        print(f"QWEN_AUDIO_CKPT_OFF rank {os.environ.get('RANK', '?')}: tower {type(tower).__name__} "
              f"layers={len(layers)}, checkpointing off for the last {min(keep_off, len(layers))} "
              f"({total} layers changed)", flush=True)
    return total


def install():
    if not _enabled() or _STATE["installed"]:
        return
    from swift.megatron.trainers.base import BaseMegatronTrainer

    original_train = BaseMegatronTrainer.train
    if getattr(original_train, "_qwen_audio_ckpt_off", False):
        return

    def train(self, train_dataset, val_dataset):
        keep_off = _count()
        try:
            for model in getattr(self, "unwrapped_models", []) or []:
                _apply(model, keep_off)
        except Exception as exc:  # noqa: BLE001
            print(f"QWEN_AUDIO_CKPT_OFF: skipped ({type(exc).__name__}: {str(exc)[:140]})", flush=True)
        return original_train(self, train_dataset, val_dataset)

    train._qwen_audio_ckpt_off = True
    BaseMegatronTrainer.train = train
    _STATE["installed"] = True
    print(f"QWEN_AUDIO_CKPT_OFF installed: {_count()} layers at the end of the audio tower will not "
          f"recompute", flush=True)
