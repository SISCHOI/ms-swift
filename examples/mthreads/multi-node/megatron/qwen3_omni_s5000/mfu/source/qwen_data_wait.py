"""How much of each step is spent waiting for the data iterator?

The fixture holds 192 sequences and a step consumes 512, so each step crosses about 2.7 epochs. If
the queue refills at an epoch boundary, the wait lands inside the step and no amount of kernel work
hides it. The R74 report's prefetch item (+11.8%) is exactly this class of stall; this measures
whether it exists here before anything is rewritten.

It wraps the training iterator's __next__ with a timer and prints the accumulated wait after each
step. It does not change what the data is or how it is produced.

    QWEN_DATA_WAIT=1 (launcher knob DATA_WAIT=1)
"""
import os
import time

_STATE = {"installed": False, "wait_s": 0.0, "calls": 0, "steps": 0, "max_single_s": 0.0}


def _enabled():
    return os.environ.get("QWEN_DATA_WAIT", "0") == "1"


class _TimedIterator:
    def __init__(self, inner):
        self._inner = inner
        self._iter = None

    def __iter__(self):
        return self

    def __next__(self):
        t0 = time.perf_counter()
        value = next(self._inner if self._iter is None else self._iter)
        waited = time.perf_counter() - t0
        _STATE["wait_s"] += waited
        _STATE["calls"] += 1
        if waited > _STATE["max_single_s"]:
            _STATE["max_single_s"] = waited
        return value


def _wrap(iterator):
    if iterator is None or isinstance(iterator, _TimedIterator):
        return iterator
    if not hasattr(iterator, "__next__"):
        return iterator
    return _TimedIterator(iterator)


def install():
    if not _enabled():
        return
    if _STATE["installed"]:
        return
    from swift.megatron.trainers.base import BaseMegatronTrainer

    original = BaseMegatronTrainer.run_train_step

    def run_train_step(self, train_data_iterator, val_data_iterator):
        before_wait = _STATE["wait_s"]
        before_calls = _STATE["calls"]
        _STATE["max_single_s"] = 0.0
        t0 = time.perf_counter()
        out = original(self, _wrap(train_data_iterator), val_data_iterator)
        elapsed = time.perf_counter() - t0
        _STATE["steps"] += 1
        wait = _STATE["wait_s"] - before_wait
        calls = _STATE["calls"] - before_calls
        print(f"QWEN_DATA_WAIT step {_STATE['steps']}: step {elapsed:.3f} s, iterator calls {calls}, "
              f"waited {1e3 * wait:.1f} ms ({100.0 * wait / max(elapsed, 1e-9):.1f}% of the step), "
              f"slowest single wait {1e3 * _STATE['max_single_s']:.1f} ms", flush=True)
        return out

    BaseMegatronTrainer.run_train_step = run_train_step
    _STATE["installed"] = True
    print("QWEN_DATA_WAIT installed: timing every next() on the training iterator", flush=True)
