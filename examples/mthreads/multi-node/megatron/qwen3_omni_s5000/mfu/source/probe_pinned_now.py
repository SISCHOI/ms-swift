"""Is the "fake pinned memory" finding still true on MUSA driver 3.3.10?

The TCP replacement was justified by a 12/01-12/02 measurement on driver 3.3.8: pin_memory=True
tensors report is_pinned() True but the process shows VmLck 16 kB / VmPin 0 kB, and CPU reads
from them run at 6-124 MiB/s against 1775 MiB/s for pageable memory. Both machines we train on
were moved to 3.3.10 on 12/05 (the other pair on 12/02), so the premise has to be re-measured.

    MTHREADS_VISIBLE_DEVICES=0 MUSA_VISIBLE_DEVICES=0 python3 probe_pinned_now.py
"""
import os
import time

import torch
import torch_musa  # noqa: F401

MB = 1 << 20
N = 256 * MB


def proc_status():
    out = {}
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith(("VmLck", "VmPin", "VmRSS")):
                out[line.split(":")[0]] = line.split(":")[1].strip()
    return out


def read_bw(t):
    """CPU touches every byte once (sum on a numpy view), bytes per second."""
    a = t.numpy()
    for _ in range(2):          # page it in
        a.sum()
    t0 = time.perf_counter()
    a.sum()
    dt = time.perf_counter() - t0
    return a.nbytes / dt / MB


print("torch", torch.__version__, "torch_musa", torch_musa.__version__)
print("driver:", open("/proc/driver/musa/version").read().strip())
print("host allocator present:", hasattr(torch.musa.memory, "host") or [n for n in dir(torch.musa.memory) if "host" in n.lower()])
print("status before:", proc_status())

pin = torch.empty(N // 2, dtype=torch.uint8, pin_memory=True)
page = torch.empty(N // 2, dtype=torch.uint8)
print("is_pinned(pin):", pin.is_pinned(), "| is_pinned(page):", page.is_pinned())
print("status after allocating 128 MB pinned:", proc_status())

bp = read_bw(pin)
bg = read_bw(page)
print(f"CPU read bandwidth: pinned {bp:.0f} MiB/s | pageable {bg:.0f} MiB/s | ratio {bp / bg:.2f}")

dev = torch.device("musa:0")
src = torch.arange(N // 8, dtype=torch.int64, device=dev).to(torch.int32).view(torch.uint8)  # 128 MB, no uint8 arange on MUSA
for name, host, nonblank in (("pinned", pin, False), ("pageable", page, True)):
    for _ in range(2):
        host.copy_(src, non_blocking=nonblank)
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):
        host.copy_(src, non_blocking=nonblank)
    torch.musa.synchronize()
    dt = (time.perf_counter() - t0) / 5
    print(f"D2H 128 MB via {name}: {dt * 1e3:.1f} ms -> {N / 2 / dt / 1e9:.2f} GB/s")
