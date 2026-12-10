"""Sample the training thread's Python stack to name the host stall.

The stage-0 trace loses 6 s per step to 64 stalls of about 94 ms each, one per micro-batch, each sitting
between a device-to-host copy and a later host-to-device copy. Correlation IDs named the copies but not
the code between them, and the trace's CPU and GPU clocks are in different domains.

This samples instead: a daemon thread reads the training thread's frame every QWEN_CPU_SAMPLE_MS
milliseconds (default 20), records the call chain, and periodically prints the most frequent chains. On a
73 s step, 20 ms sampling gives about 3,650 samples per step -- enough for the 94 ms stalls to show up as
a clear spike if they are Python-side.

Stacks are reported as "file:line in function" from the outermost training call inward, trimmed to the
last few frames so the interesting part is not buried.

    QWEN_CPU_SAMPLE=1 (launcher knob CPU_SAMPLE=1), interval via QWEN_CPU_SAMPLE_MS.
    QWEN_CPU_SAMPLE_SECONDS (default 20) sets how often the summary prints.
"""
import collections
import os
import sys
import threading
import time
import traceback

_STATE = {"started": False, "samples": 0, "stopped": False}


def _enabled():
    return os.environ.get("QWEN_CPU_SAMPLE", "0") == "1"


def _interval():
    try:
        return max(1.0, float(os.environ.get("QWEN_CPU_SAMPLE_MS", "20"))) / 1e3
    except ValueError:
        return 0.02


def _report_seconds():
    try:
        return max(5.0, float(os.environ.get("QWEN_CPU_SAMPLE_SECONDS", "20")))
    except ValueError:
        return 20.0


def _short_stack(frame, limit=14):
    """Call chain, outermost first, as file:line in function."""
    frames = []
    while frame is not None and len(frames) < limit:
        code = frame.f_code
        frames.append(f"{os.path.basename(code.co_filename)}:{frame.f_lineno} in {code.co_name}")
        frame = frame.f_back
    frames.reverse()
    return tuple(frames)


def _root():
    try:
        from swift.megatron.trainers.base import BaseMegatronTrainer

        return BaseMegatronTrainer
    except Exception:  # noqa: BLE001
        return None


def _sampler(train_thread_id, interval, report_every):
    import _thread

    counter = collections.Counter()
    last_report = time.time()
    while not _STATE["stopped"]:
        time.sleep(interval)
        frame = sys._current_frames().get(train_thread_id)
        if frame is None:
            continue
        stack = _short_stack(frame)
        counter[stack] += 1
        _STATE["samples"] += 1
        now = time.time()
        if now - last_report >= report_every:
            last_report = now
            _print_report(counter, span=report_every)
            counter.clear()


def _print_report(counter, span):
    total = sum(counter.values())
    if not total:
        return
    rank = os.environ.get("RANK", "?")
    print(f"QWEN_CPU_SAMPLE rank {rank}: {total} samples over {span:.0f} s, top stacks:", flush=True)
    for stack, count in counter.most_common(8):
        share = 100.0 * count / total
        print(f"  {share:5.1f}% x{count:5d}  " + " <- ".join(stack[-5:])[:200], flush=True)
    hot, _ = counter.most_common(1)[0]
    print("  full chain of the hottest stack: " + " <- ".join(hot)[:900], flush=True)


def install():
    if not _enabled() or _STATE["started"]:
        return
    _STATE["started"] = True
    trainer = _root()
    if trainer is None:
        print("QWEN_CPU_SAMPLE: trainer not found, sampler not armed", flush=True)
        return
    original_train = trainer.train
    if getattr(original_train, "_qwen_cpu_sampler", False):
        return

    def train(self, train_dataset, val_dataset):
        main = threading.main_thread()
        thread = threading.Thread(target=_sampler,
                                  args=(main.ident, _interval(), _report_seconds()),
                                  name="qwen-cpu-sampler", daemon=True)
        thread.start()
        print(f"QWEN_CPU_SAMPLE armed on rank {os.environ.get('RANK', '?')}: "
              f"{_interval() * 1e3:.0f} ms interval, reporting every {_report_seconds():.0f} s", flush=True)
        try:
            return original_train(self, train_dataset, val_dataset)
        finally:
            _STATE["stopped"] = True

    train._qwen_cpu_sampler = True
    trainer.train = train
    print("QWEN_CPU_SAMPLE installed", flush=True)
