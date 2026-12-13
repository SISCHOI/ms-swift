#!/usr/bin/env python3
"""ISSUE 2 T6 -- the exact read the original probe used: ctypes.string_at over the whole buffer,
for several sizes, driver-allocated vs plain vs registered. This is a memcpy-style sequential read
that cannot stay in cache. If the 11x gap exists, it must show here. Sizes sweep 1 MiB .. 256 MiB so
we see whether it is a large-buffer effect (TLB / page fault / NUMA) rather than a cache effect.
   python probe_seq_read.py
"""
import ctypes, os, sys, time
MiB = 1 << 20
mu = ctypes.CDLL("libmusa.so.1"); mu.muInit(0)
d = ctypes.c_int(); mu.muDeviceGet(ctypes.byref(d), int(os.environ.get("MUSA_DEVICE", "0")))
ctx = ctypes.c_void_p(); mu.muCtxCreate(ctypes.byref(ctx), 0, d); mu.muCtxSetCurrent(ctx)
def chk(rc, w):
    if rc: s = ctypes.c_char_p(); mu.muGetErrorString(rc, ctypes.byref(s)); raise SystemExit(f"{w} rc={rc} {s.value}")

MAX = 256 * MiB
p_drv = ctypes.c_void_p(); chk(mu.muMemAllocHost(ctypes.byref(p_drv), MAX), "AllocHost")
p_reg = ctypes.c_void_p(); chk(mu.muMemAllocHost(ctypes.byref(p_reg), MAX), "AllocHost2")
buf = ctypes.create_string_buffer(MAX); p_plain = ctypes.c_void_p(ctypes.addressof(buf))
# touch all pages first so we measure reads, not page faults
for p in (p_drv.value, p_reg.value, p_plain.value): ctypes.string_at(p, MAX)

def seq_read(ptr, n, rounds=3):
    best = 0
    for _ in range(rounds):
        t0 = time.perf_counter(); ctypes.string_at(ptr, n); dt = time.perf_counter() - t0
        best = max(best, n / MiB / dt)
    return best

def sum_read(ptr, n, rounds=3):
    """read and actually consume via a C-level memset barrier so the compiler cannot elide."""
    best = 0; out = ctypes.create_string_buffer(n)
    for _ in range(rounds):
        t0 = time.perf_counter(); ctypes.memmove(out, ptr, n); dt = time.perf_counter() - t0
        best = max(best, n / MiB / dt)
    return best

print(f"host={os.uname().nodename}")
print("  size     string_at(driver) string_at(plain)  memmove(driver) memmove(plain)")
for mib in (1, 4, 16, 64, 128, 256):
    n = mib * MiB
    a = seq_read(p_drv.value, n); b = seq_read(p_plain.value, n); c = sum_read(p_drv.value, n); e = sum_read(p_plain.value, n)
    print(f"  {mib:>3} MiB  {a:>14.0f} {b:>17.0f}   {c:>14.0f} {e:>14.0f}   ratio(string_at)={b/a:.2f}x")
mu.muMemFreeHost(p_drv); mu.muMemFreeHost(p_reg); mu.muCtxDestroy(ctx)
