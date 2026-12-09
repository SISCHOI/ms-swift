"""Keep the Adam moments in host memory between steps, so the device holds only what training needs.

Why: micro-batch 2 does not fit this 80 GiB card unless attention recompute is turned back on, and
the recompute costs about what halving the pipeline handoffs saves (measured: 76.18 s with
recompute vs 75.63 s without, at micro-batch 1 and 2). The moments are the memory that separates the
two: the probe shows 2.83 GiB of sharded parameters per rank and two fp32 moments each, put by the
R74 report at 9.4-12.4 GiB per rank for its two stages.

What this does: finds every torch optimizer under Megatron's ChainedOptimizer/DistributedOptimizer
wrappers, and wraps its step so the moments move to the device just before the update and back to
host memory just after. The arithmetic stays in FusedAdam on the device; only the residency changes.
The price is one round trip per step (about two times the moment bytes), which is measured, not
assumed.

Falls back to leaving the optimizer alone if anything does not match.

    QWEN_OPT_PAGING=1 (launcher knob OPT_PAGING=1)
    QWEN_OPT_PAGING_DEBUG=1 prints per-step traffic and timings for the first few steps.
"""
import os
import time

import torch

_STATE = {"wrapped": 0, "calls": 0, "bytes": 0, "in_s": 0.0, "out_s": 0.0}
_ATTRS = ("optimizer", "base_optimizer", "inner_optimizer", "optimizers", "chained_optimizers")
_KEYS = ("exp_avg", "exp_avg_sq")


def _enabled():
    return os.environ.get("QWEN_OPT_PAGING", "0") == "1"


def _debug():
    return os.environ.get("QWEN_OPT_PAGING_DEBUG", "0") == "1"


def _collect(opt, depth=0, seen=None, out=None):
    if seen is None:
        seen = set()
    if out is None:
        out = []
    if opt is None or id(opt) in seen or depth > 6:
        return out
    seen.add(id(opt))
    out.append(opt)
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


def _move(optimizer, target):
    """Move the moments of one optimizer to `target` ('musa' or 'cpu'), returning the bytes moved."""
    moved = 0
    try:
        state = optimizer.state
    except Exception:  # noqa: BLE001
        return 0
    for st in state.values():
        if not isinstance(st, dict):
            continue
        for key in _KEYS:
            value = st.get(key)
            if torch.is_tensor(value) and value.device.type != target:
                st[key] = value.to(target, non_blocking=False)
                moved += value.numel() * value.element_size()
    return moved


def _wrap(optimizer):
    wrapped = 0
    for candidate in _collect(optimizer):
        if not isinstance(candidate, torch.optim.Optimizer):
            continue
        original_step = candidate.step
        if getattr(original_step, "_qwen_paged", False):
            continue

        def step(self, *args, __original=original_step, **kwargs):
            t0 = time.perf_counter()
            _STATE["bytes"] += _move(self, "musa")
            t1 = time.perf_counter()
            out = __original(*args, **kwargs)
            t2 = time.perf_counter()
            _move(self, "cpu")
            t3 = time.perf_counter()
            _STATE["in_s"] += t1 - t0
            _STATE["out_s"] += t3 - t2
            _STATE["calls"] += 1
            if _debug() and _STATE["calls"] <= 4:
                print(f"QWEN_OPT_PAGING step {_STATE['calls']}: page-in {1e3 * (t1 - t0):.1f} ms, "
                      f"step {1e3 * (t2 - t1):.1f} ms, page-out {1e3 * (t3 - t2):.1f} ms, "
                      f"total moved {_STATE['bytes'] / 2**30:.2f} GiB", flush=True)
            return out

        step._qwen_paged = True
        candidate.step = step.__get__(candidate, type(candidate))
        wrapped += 1
    return wrapped


def install():
    if not _enabled():
        return
    from swift.megatron.trainers.base import BaseMegatronTrainer

    original = BaseMegatronTrainer.train
    if getattr(original, "_qwen_opt_paging", False):
        return

    def train(self, train_dataset, val_dataset):
        if _STATE["wrapped"] == 0:
            count = _wrap(getattr(self, "optimizer", None))
            _STATE["wrapped"] = count
            print(f"QWEN_OPT_PAGING installed: {count} optimizer(s) will keep their moments in host "
                  f"memory between steps", flush=True)
        return original(self, train_dataset, val_dataset)

    train._qwen_opt_paging = True
    BaseMegatronTrainer.train = train
    print("QWEN_OPT_PAGING wrapped the trainer", flush=True)
