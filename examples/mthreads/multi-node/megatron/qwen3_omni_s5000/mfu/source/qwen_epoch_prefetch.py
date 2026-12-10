"""Cross the epoch boundary without stalling: prefetch the next epoch in a background thread.

Measured on this stack: a step waits 1.76-2.75 s on the data iterator, with single waits of
0.8-1.8 s. The fingerprint matches swift's cyclic_iter: at every epoch end it re-iterates the
DataLoader (`for x in iterable`), which builds a fresh multiprocessing iterator and discards the
batches the workers had already prefetched. The first batch of the new epoch then costs one audio
decode (~0.7 s) on the critical path. A step crosses about 2.7 epochs on this fixture, so the stall
lands roughly twice per step.

This patch keeps swift's epoch logic -- it wraps the same generator -- and puts a bounded queue
between it and the trainer: a background thread pulls micro-batches ahead, so when the training
thread finishes an epoch the first batches of the next one are already decoded. That is the same
idea as the R74 report's prefetch item, applied where the stall actually is.

The producer thread owns the data iterator; the training thread only takes from the queue.
Falls back to the stock generator whenever the knob is off.

    QWEN_EPOCH_PREFETCH=1 (launcher knob EPOCH_PREFETCH=1), depth via QWEN_EPOCH_PREFETCH_DEPTH
    (default 8 micro-batches ahead).
"""
import os
import queue
import threading

_STATE = {"wrapped": 0}


def _enabled():
    return os.environ.get("QWEN_EPOCH_PREFETCH", "0") == "1"


def _depth():
    try:
        return max(1, int(os.environ.get("QWEN_EPOCH_PREFETCH_DEPTH", "8")))
    except ValueError:
        return 8


def _device():
    """Device to pre-stage batches on, or None to keep the prefetch host-side."""
    if os.environ.get("QWEN_EPOCH_PREFETCH_DEVICE", "0") != "1":
        return None
    import torch

    try:
        return torch.device(f"musa:{torch.musa.current_device()}")
    except Exception:  # noqa: BLE001
        return None


def _to_device(item, device):
    """Move a batch (dict/list/tensor) to the device. Done in the prefetch thread, so the host-to-device
    copy happens off the training thread's critical path; the trainer's own move then becomes a no-op."""
    import torch

    if torch.is_tensor(item):
        return item.to(device, non_blocking=True)
    if isinstance(item, dict):
        return {key: _to_device(value, device) for key, value in item.items()}
    if isinstance(item, (list, tuple)):
        moved = [_to_device(value, device) for value in item]
        return type(item)(moved) if not hasattr(item, "_fields") else type(item)(*moved)
    return item


def _prefetch(generator, depth):
    device = _device()
    q = queue.Queue(maxsize=depth)
    stop = threading.Event()
    state = {"error": None}

    def producer():
        try:
            for item in generator:
                if stop.is_set():
                    break
                while not stop.is_set():
                    try:
                        q.put(("data", item if device is None else _to_device(item, device)), timeout=0.5)
                        break
                    except queue.Full:
                        continue
        except Exception as exc:  # noqa: BLE001
            state["error"] = exc
        finally:
            while True:
                try:
                    q.put(("end", None), timeout=0.5)
                    break
                except queue.Full:
                    if stop.is_set():
                        break

    thread = threading.Thread(target=producer, name="qwen-epoch-prefetch", daemon=True)
    thread.start()
    try:
        while True:
            kind, value = q.get()
            if kind == "end":
                if state["error"] is not None:
                    raise state["error"]
                return
            yield value
    finally:
        stop.set()


def install():
    if not _enabled():
        return
    from swift.megatron.trainers.base import BaseMegatronTrainer

    original = BaseMegatronTrainer.cyclic_iter
    if getattr(original, "_qwen_epoch_prefetch", False):
        return

    def cyclic_iter(self, iterable, use_origin_cyclic=False):
        return _prefetch(original(self, iterable, use_origin_cyclic), _depth())

    cyclic_iter._qwen_epoch_prefetch = True
    BaseMegatronTrainer.cyclic_iter = cyclic_iter
    print(f"QWEN_EPOCH_PREFETCH installed: {_depth()} micro-batches prefetched across epoch "
          f"boundaries", flush=True)
