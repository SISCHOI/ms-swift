"""Report the optimizer's shape and how much memory its Adam moments hold.

Paging the moments to host memory only makes sense if they are big enough to matter and if they can
be found reliably through Megatron's optimizer wrappers (ChainedOptimizer -> inner optimizers ->
param groups -> state). This walks only real torch.optim.Optimizer instances, guards every step, and
prints the tree plus the parameter and moment bytes. Training is unaffected.

  QWEN_OPT_PROBE=1 (launcher knob OPT_PROBE=1)
"""
import os

import torch

_STATE = {"done": False}
_ATTRS = ("optimizer", "base_optimizer", "inner_optimizer", "optimizers", "chained_optimizers")


def _enabled():
    return os.environ.get("QWEN_OPT_PROBE", "0") == "1"


def _collect(opt, depth=0, seen=None, out=None):
    """Collect every torch.optim.Optimizer reachable through the wrapper attributes."""
    if seen is None:
        seen = set()
    if out is None:
        out = []
    if opt is None or id(opt) in seen or depth > 6:
        return out
    seen.add(id(opt))
    out.append((depth, opt))
    for name in _ATTRS:
        try:
            value = getattr(opt, name, None)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(value, (list, tuple)):
            for item in value:
                _collect(item, depth + 1, seen, out)
        elif value is not None:
            _collect(value, depth + 1, seen, out)
    return out


def _report(trainer, optimizer):
    found = _collect(optimizer)
    print(f"QWEN_OPT_PROBE: trainer {type(trainer).__name__}, optimizer {type(optimizer).__name__}, "
          f"{len(found)} optimizer object(s)", flush=True)
    total_params = 0
    total_moments = 0
    for depth, opt in found:
        is_torch_opt = isinstance(opt, torch.optim.Optimizer)
        print(f"QWEN_OPT_PROBE   {'  ' * depth}{type(opt).__name__} torch_optimizer={is_torch_opt}", flush=True)
        if not is_torch_opt:
            continue
        try:
            groups = opt.param_groups
        except Exception:  # noqa: BLE001
            continue
        params = 0
        for group in groups:
            for p in group.get("params", []):
                params += p.numel() * p.element_size()
        moments = 0
        by_key = {}
        try:
            items = list(opt.state.items())
        except Exception:  # noqa: BLE001
            items = []
        for _pid, st in items:
            if not isinstance(st, dict):
                continue
            for key, value in st.items():
                if torch.is_tensor(value) and value.numel() > 0:
                    nbytes = value.numel() * value.element_size()
                    by_key[key] = by_key.get(key, 0) + nbytes
                    if "exp_avg" in key:
                        moments += nbytes
        total_params += params
        total_moments += moments
        detail = ", ".join(f"{k} {v / 2**30:.2f} GiB" for k, v in sorted(by_key.items()))
        print(f"QWEN_OPT_PROBE     params {params / 2**30:.2f} GiB, moments {moments / 2**30:.2f} GiB "
              f"({detail})", flush=True)
    print(f"QWEN_OPT_PROBE: TOTAL params {total_params / 2**30:.2f} GiB, "
          f"exp_avg(+sq) {total_moments / 2**30:.2f} GiB", flush=True)


def install():
    if not _enabled():
        return
    from swift.megatron.trainers.base import BaseMegatronTrainer

    original = BaseMegatronTrainer.train
    if getattr(original, "_qwen_opt_probe", False):
        return

    def train(self, train_dataset, val_dataset):
        if not _STATE["done"]:
            _STATE["done"] = True
            try:
                _report(self, getattr(self, "optimizer", None))
            except Exception as exc:  # noqa: BLE001
                print(f"QWEN_OPT_PROBE: report failed: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
        return original(self, train_dataset, val_dataset)

    train._qwen_opt_probe = True
    BaseMegatronTrainer.train = train
    print("QWEN_OPT_PROBE installed", flush=True)
