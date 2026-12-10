"""Name the CPU work inside the GPU's long idle gaps, using profiler correlation IDs.

The stage-0 trace loses 6 s per step to 64 gaps of about 94 ms each, one per micro-batch, each bounded by
a device-to-host copy and a later host-to-device copy. Raw timestamps cannot attribute them because the
CPU and GPU event streams in this MUSA trace use different clock origins.

torch.profiler does provide the link: every kernel event carries a `correlation` id and the CPU operator
that launched it carries the matching `External id`. So for each gap, take the next kernel after the gap,
find the CPU op that launched it, and report that op's name and duration -- that CPU op is what the GPU
was waiting for.

    python3 gap_owner_corr.py <trace.json> [min_gap_ms]
"""
import collections
import json
import sys


def main():
    path = sys.argv[1]
    min_gap_ms = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
    with open(path) as handle:
        data = json.load(handle)
    events = data.get("traceEvents", data) if isinstance(data, dict) else data

    gpu = []
    launcher = {}
    for event in events:
        if not isinstance(event, dict):
            continue
        name = event.get("name", "")
        category = event.get("cat", "")
        timestamp = event.get("ts")
        duration = event.get("dur")
        args = event.get("args") or {}
        if category in ("kernel", "Kernel", "gpu_memcpy", "Memcpy"):
            if timestamp is not None and duration is not None:
                gpu.append((timestamp, timestamp + duration, name, args.get("correlation")))
        elif category in ("cpu_op", "Operator", "python_function", "user_annotation"):
            external = args.get("External id")
            if external is not None:
                launcher[external] = (name, category, duration, timestamp)

    if not gpu:
        print("no gpu events with timestamps")
        return
    gpu.sort(key=lambda item: item[0])

    busy = []
    for start, end, name, corr in gpu:
        if busy and start <= busy[-1][1]:
            busy[-1][1] = max(busy[-1][1], end)
        else:
            busy.append([start, end, corr, name])

    gaps = []
    for index, (before, after) in enumerate(zip(busy, busy[1:])):
        size = after[0] - before[1]
        if size >= min_gap_ms * 1000:
            gaps.append((before[1], after[0], size, after[2], after[3]))
    gaps.sort(key=lambda item: -item[2])
    print(f"gpu span {busy[-1][1] - busy[0][0]:.0f} us, gaps >= {min_gap_ms} ms: {len(gaps)}")

    owner = collections.Counter()
    owner_ms = collections.Counter()
    for gap_start, gap_end, size, corr, kernel_name in gaps[:16]:
        entry = launcher.get(corr)
        if entry is None:
            owner[f"(no launcher for corr {corr}) {kernel_name[:60]}"] += 1
            continue
        name, category, duration, timestamp = entry
        owner[name] += 1
        owner_ms[name] += (duration or 0) / 1e3
        print(f"  gap {size / 1e3:7.2f} ms -> next kernel '{kernel_name[:52]}' "
              f"launched by {category} '{name[:70]}' ({duration / 1e3 if duration else 0:.2f} ms)")

    print("--- CPU ops that launched the kernel after each large gap ---")
    for name, count in owner.most_common(14):
        print(f"  x{count:3d}  cpu={owner_ms[name]:8.1f} ms  {name[:110]}")


if __name__ == "__main__":
    main()
