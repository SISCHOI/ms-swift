"""Freeze the vision tower, which nothing uses any more.

With SKIP_DUMMY_VISION=1 the vision encoder never runs: image-less batches no longer build the dummy
16x16 grid that used to force a full vision forward. Its 566.9 M parameters therefore receive no
gradient, yet without this patch they still take part in gradient reduction and in the optimizer step.

Megatron filters both by `requires_grad` -- distributed_data_parallel.py skips parameters that do not
require grad when it builds the gradient buckets, and the optimizer does the same when it builds its
parameter groups. So freezing the tower before the DDP wrapper is created removes both costs.

The freezing hook wraps DistributedDataParallel.__init__, which runs after the model is built and before
the optimizer exists, and it matches parameters by name so it does not depend on where the bridge hangs
the tower.

    QWEN_FREEZE_VISION=1 (launcher knob FREEZE_VISION=1)
"""
import os

_STATE = {"installed": False, "frozen": 0}


def _enabled():
    return os.environ.get("QWEN_FREEZE_VISION", "0") == "1"


def _log(message):
    print(f"QWEN_FREEZE_VISION rank {os.environ.get('RANK', '?')}: {message}", flush=True)


def _is_vision(name):
    """The visual encoder only. The bridge nests both towers under a `vision_tower` module, so a name
    test for "vision" alone would also catch the audio tower, which must stay trainable."""
    low = name.lower()
    if "audio" in low:
        return False
    return (low.startswith("visual") or low.startswith("vision.visual")
            or ".visual." in low or low.startswith("vision_tower.visual"))


def install():
    if not _enabled() or _STATE["installed"]:
        return
    from megatron.core.distributed import distributed_data_parallel as ddp_module

    original_init = ddp_module.DistributedDataParallel.__init__

    def patched_init(self, *args, **kwargs):
        # swift calls DP(config=..., module=...) with keywords, so do not name the module positionally.
        module = kwargs.get("module")
        if module is None and args:
            module = args[0]
        try:
            total = 0
            frozen = 0
            for name, param in (module.named_parameters() if module is not None else []):
                if not _is_vision(name):
                    continue
                total += param.numel()
                if param.requires_grad:
                    param.requires_grad_(False)
                    param.grad = None
                    frozen += 1
            if frozen:
                _STATE["frozen"] += frozen
                _log(f"froze {frozen} vision parameter tensors ({total / 1e6:.1f} M parameters) "
                     f"before the DDP wrapper, so they leave gradient reduction and the optimizer")
        except Exception as exc:  # noqa: BLE001
            _log(f"freeze skipped: {type(exc).__name__}: {str(exc)[:140]}")
        return original_init(self, *args, **kwargs)

    ddp_module.DistributedDataParallel.__init__ = patched_init
    _STATE["installed"] = True
    print("QWEN_FREEZE_VISION installed", flush=True)
