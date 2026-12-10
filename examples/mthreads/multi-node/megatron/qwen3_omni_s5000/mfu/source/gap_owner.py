"""Which CPU operations run inside the GPU's long idle gaps?

The stage-0 trace shows 12.85 s of GPU idle in a 73.24 s span. The single largest class is 64 gaps of
about 94 ms each, each bounded by a device-to-host copy followed by a host-to-device copy -- one per
micro-batch. A gap that long is not a copy; it is CPU work that the GPU is waiting for. This finds the
largest gaps and reports which CPU ops overlap them, so the responsible code path can be named.

    python3 gap_owner.py <trace.json> [min_gap_ms]
"""
import collections
import json
import sys


def load_events(path):
    with open(path) as handle:
        data = json.load(handle)
    events = data.get("traceEvents", data) if isinstance(data, dict) else data
    return events


def main():
    path = sys.argv[1]
    min_gap_ms = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
    events = load_events(path)

    gpu = []
    cpu = []
    for event in events:
        if not isinstance(event, dict):
            continue
        category = event.get("cat", "")
        timestamp = event.get("ts")
        duration = event.get("dur")
        if timestamp is None or duration is None:
            continue
        if category in ("kernel", "gpu_memcpy", "gpu_user_annotation", "Memcpy", "gpu_memset"):
            gpu.append((timestamp, timestamp + duration, event.get("name", ""), category))
        elif category in ("cpu_op", "python_function", "user_annotation", "Operator"):
            cpu.append((timestamp, timestamp + duration, event.get("name", ""), category))

    if not gpu:
        print("no gpu events found")
        return
    gpu.sort()
    cpu.sort()

    # Merge GPU kernel intervals into busy spans, then measure the gaps between them.
    busy = []
    for start, end, _, _ in gpu:
        if busy and start <= busy[-1][1]:
            busy[-1][1] = max(busy[-1][1], end)
        else:
            busy.append([start, end])

    gaps = []
    for before, after in zip(busy, busy[1:]):
        size = after[0] - before[1]
        if size >= min_gap_ms * 1000:
            gaps.append((before[1], after[0], size))
    gaps.sort(key=lambda item: -item[2])
    print(f"span {busy[-1][1] - busy[0][0]:.2f} ms, {len(busy)} busy spans, "
          f"{len(gaps)} gaps >= {min_gap_ms} ms")

    owner_ms = collections.Counter()
    owner_count = collections.Counter()
    stack_owner = collections.Counter()
    for gap_start, gap_end, size in gaps[:12]:
        print(f"  gap {size / 1e3:8.2f} ms at {gap_start / 1e6:8.3f} s")
        for start, end, name, _ in cpu:
            if end <= gap_start or start >= gap_end:
                continue
            overlap = min(end, gap_end) - max(start, gap_start)
            owner_ms[name] += overlap / 1e3
            owner_count[name] += 1
        # Python-level owners are the most useful to name a call site.
        for start, end, name, category in cpu:
            if category == "python_function" and start <= gap_start < end:
                stack_owner[name] += 1

    print("--- CPU ops overlapping the largest gaps (total overlap ms, count) ---")
    for name, total in owner_ms.most_common(18):
        print(f"  {total:9.1f} ms  x{owner_count[name]:6d}  {name[:110]}")
    if stack_owner:
        print("--- python function active at gap start (count) ---")
        for name, total in stack_owner.most_common(10):
            print(f"  x{total:4d}  {name[:110]}")


if __name__ == "__main__":
    main()
