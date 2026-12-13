#!/usr/bin/env python3
"""ISSUE 2 MINIMAL UNIT -- one muMemAllocHost(1 MiB) + one sequential CPU read. That is the defect.
GPU read is measured on a separate 256 MiB buffer because a 1 MiB memcpy is too small to time
(the driver coalesces it); the point of the GPU line is only "the GPU path is unaffected".
   python probe_min_unit.py            (host, no container, no torch, ~15 s)
3.3.8  (worker33020): CPU ~130 MiB/s    3.3.10 (worker33021): CPU ~45000 MiB/s   (≈350x)
"""
import ctypes, os, subprocess, time
MiB = 1 << 20
mu = ctypes.CDLL("libmusa.so.1"); mu.muInit(0)
d = ctypes.c_int(); mu.muDeviceGet(ctypes.byref(d), 0)
ctx = ctypes.c_void_p(); mu.muCtxCreate(ctypes.byref(ctx), 0, d); mu.muCtxSetCurrent(ctx)
def chk(rc, w):
    if rc: s = ctypes.c_char_p(); mu.muGetErrorString(rc, ctypes.byref(s)); raise SystemExit(f"{w} rc={rc} {s.value}")

# --- THE DEFECT: 1 MiB driver-allocated host memory, read once by the CPU ----------------------
N = 1 << 20
p = ctypes.c_void_p(); chk(mu.muMemAllocHost(ctypes.byref(p), N), "muMemAllocHost")
ctypes.string_at(p.value, N)                                   # fault in; not timed
best = 0.0
for _ in range(20):
    t0 = time.perf_counter(); ctypes.string_at(p.value, N); best = max(best, N / MiB / (time.perf_counter() - t0))
cpu = best

# --- CONTROL: GPU reads a 256 MiB driver buffer (same allocation API) --------------------------
M = 256 << 20
pg = ctypes.c_void_p(); chk(mu.muMemAllocHost(ctypes.byref(pg), M), "AllocHost256")
ctypes.string_at(pg.value, M)
q = ctypes.c_void_p(); chk(mu.muMemAlloc(ctypes.byref(q), M), "Alloc")
chk(mu.muMemcpy(q, pg, M, 4), "H2D"); chk(mu.muCtxSynchronize(), "sync")
best = 0.0
for _ in range(5):
    t0 = time.perf_counter(); chk(mu.muMemcpy(q, pg, M, 4), "H2D"); chk(mu.muCtxSynchronize(), "sync")
    best = max(best, M / MiB / (time.perf_counter() - t0) / 1024)
gpu = best

drv = subprocess.run("mthreads-gmi 2>/dev/null | grep -i 'driver version' | awk '{print $NF}'", shell=True, capture_output=True, text=True).stdout.strip()
print(f"host={os.uname().nodename} driver={drv}")
print(f"RESULT cpu_read_1MiB_MiB_s={cpu:.0f}  gpu_read_256MiB_GiB_s={gpu:.1f}")
mu.muMemFreeHost(p); mu.muMemFreeHost(pg); mu.muMemFree(q); mu.muCtxDestroy(ctx)
