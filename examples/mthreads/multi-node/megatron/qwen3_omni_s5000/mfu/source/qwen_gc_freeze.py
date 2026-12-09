"""Freeze the long-lived Python objects at training start, so the GC stops re-scanning the model.

Why this can matter here: swift only turns the collector off when `--manual-gc` is set
(`swift/megatron/callbacks/default_flow.py`, `on_train_begin`). Without that flag the default
generational collector stays on, and its older-generation passes scan the whole heap -- the model,
the optimizer, the framework's caches -- in the middle of a step. The R74 report lists the same
change at 74.8 -> 68.0 s (10%) on its run.

What this does, once, at the start of `BaseMegatronTrainer.train()`:
  gc.collect()   # clean up init garbage, including reference cycles
  gc.freeze()    # move everything still alive into the permanent generation
After that the collector keeps working normally for new objects, but never walks the frozen set.

`QWEN_GC_DEBUG=1` additionally prints the collector's counters at the start of the first few steps,
so whether collections actually happen during a step is measured rather than assumed.
"""
import gc
import os

_STATE = {"calls": 0}


def _enabled():
    return os.environ.get("QWEN_GC_FREEZE", "0") == "1"


def _debug():
    return os.environ.get("QWEN_GC_DEBUG", "0") == "1"


def _stats_line(tag):
    stats = gc.get_stats()
    return (f"QWEN_GC {tag}: objects={len(gc.get_objects())} count={gc.get_count()} "
            f"collections={[s['collections'] for s in stats]} "
            f"collected={[s['collected'] for s in stats]} frozen={gc.get_freeze_count()}")


def install():
    if not _enabled():
        return
    from swift.megatron.trainers.base import BaseMegatronTrainer

    original = BaseMegatronTrainer.train
    if getattr(original, "_qwen_gc_freeze", False):
        return

    def train(self, train_dataset, val_dataset):
        _STATE["calls"] += 1
        if _STATE["calls"] == 1:
            before = len(gc.get_objects())
            gc.collect()
            gc.freeze()
            print(f"QWEN_GC_FREEZE: collected then froze {gc.get_freeze_count()} of {before} objects "
                  f"before the first step", flush=True)
            if _debug():
                print(_stats_line("after freeze"), flush=True)
        return original(self, train_dataset, val_dataset)

    train._qwen_gc_freeze = True
    BaseMegatronTrainer.train = train

    if _debug():
        # Per-step counters: printed from the step wrapper so a collection that lands inside a
        # step is visible without a profiler.
        step_original = BaseMegatronTrainer.run_train_step

        def run_train_step(self, train_data_iterator, val_data_iterator):
            if _STATE["calls"] <= 6:
                print(_stats_line(f"step {_STATE['calls']} begin"), flush=True)
            out = step_original(self, train_data_iterator, val_data_iterator)
            if _STATE["calls"] <= 6:
                print(_stats_line(f"step {_STATE['calls']} end"), flush=True)
            return out

        BaseMegatronTrainer.run_train_step = run_train_step
    print("QWEN_GC_FREEZE installed: gc.collect()+gc.freeze() at training start", flush=True)
