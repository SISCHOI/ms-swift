"""Diagnose what is wrong with torch_musa's "pinned" host memory on driver 3.3.8.

Every measurement so far shows: is_pinned() True, VmLck/VmPin 0, CPU reads 66-69 MiB/s (3.3.8)
against ~3 GB/s on 3.3.10, while D2H into the same buffer is a healthy 54.8 GB/s.

Two hypotheses are separable by measurement:
  a) the buffer is not locked and additionally mapped uncached/write-combined (WC): CPU reads
     would be catastrophically slow while CPU writes are fast, and mlock would not help;
  b) the buffer is merely un-locked pageable memory that is being re-faulted or copied: CPU read
     and write should be similar, and mlock would help.

So this probe reports, per buffer type: CPU read BW, CPU write BW, and both again after mlock().
"""
import ctypes
import time

import torch
import torch_musa  # noqa: F401

MB = 1 << 20
N = 256 * MB
libc = ctypes.CDLL("libc.so.6", use_errno=True)


def status():
    out = {}
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith(("VmLck", "VmPin", "VmRSS")):
                out[line.split(":")[0]] = line.split(":")[1].strip()
    return out


def read_bw(t, rounds=3):
    a = t.numpy()
    a.sum()
    best = 1e9
    for _ in range(rounds):
        t0 = time.perf_counter()
        a.sum()
        best = min(best, time.perf_counter() - t0)
    return a.nbytes / best / MB      # MiB/s


def write_bw(t, rounds=3):
    a = t.numpy()
    best = 1e9
    for _ in range(rounds):
        t0 = time.perf_counter()
        a[:] = 1
        best = min(best, time.perf_counter() - t0)
    return a.nbytes / best / MB      # MiB/s


def try_mlock(t):
    addr = t.data_ptr()
    rc = libc.mlock(ctypes.c_void_p(addr), ctypes.c_size_t(t.numel()))
    return rc, ctypes.get_errno()


print("driver:", open("/proc/driver/musa/version").read().strip())
print("status before:", status())

for name, pin in (("pageable", False), ("pinned", True)):
    buf = torch.empty(N // 2, dtype=torch.uint8, pin_memory=pin)
    print(f"\n[{name}] is_pinned={buf.is_pinned()}  status={status()}")
    print(f"[{name}] CPU read  {read_bw(buf):8.0f} MiB/s")
    print(f"[{name}] CPU write {write_bw(buf):8.0f} MiB/s")
    rc, err = try_mlock(buf)
    print(f"[{name}] mlock rc={rc} errno={err}  status={status()}")
    print(f"[{name}] after mlock: read {read_bw(buf):8.0f} MiB/s  write {write_bw(buf):8.0f} MiB/s")
    del buf
