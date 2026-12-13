#!/usr/bin/env python3
"""ISSUE 2 -- WHY is CPU read of driver-allocated host memory slow on 3.3.8? Not "how slow" -- why.

Three mechanisms could explain an 11x CPU-read gap, each with a distinct fingerprint:
  (a) Uncacheable / write-combining mapping  -> bandwidth independent of access pattern; random and
                                                sequential reads equally slow; small buffers NOT cached
  (b) NUMA / remote-socket memory             -> fast locally, slow from the other socket; fixed ratio
  (c) Cache-line eviction by concurrent DMA    -> would need a GPU peer; absent here

Tests, each printing a number, no torch, no container needed beyond the driver API:
  T1 read bandwidth vs stride (1B, 64B, 4096B)  -- (a) gives flat curve, normal RAM peaks at 64B
  T2 pagemap flags of the allocated pages       -- UC/WC pages show different soft-dirty/present combos
  T3 same test pinned to each NUMA node         -- (b) shows a node-dependent ratio
  T4 madvice(WB) / mprotect attempts            -- whether the mapping is changeable from user space
  T5 memcpy THROUGH the CPU vs GPU read         -- separates "CPU can't read" from "memory is slow"
Usage: python probe_why_slow.py [MiB]
"""
import ctypes, ctypes.util, os, sys, time

MiB = int(sys.argv[1]) if len(sys.argv) > 1 else 256
N = MiB << 20
dev = os.environ.get("MUSA_DEVICE", "0")

mu = ctypes.CDLL("libmusa.so.1")
mu.muInit(0)
mu.muDeviceGet.ctypes = None
d = ctypes.c_int()
mu.muDeviceGet(ctypes.byref(d), int(dev))
ctx = ctypes.c_void_p()
mu.muCtxCreate(ctypes.byref(ctx), 0, d)
mu.muCtxSetCurrent(ctx)

def chk(rc, what):
    if rc != 0:
        s = ctypes.c_char_p(); mu.muGetErrorString(rc, ctypes.byref(s))
        raise SystemExit(f"{what} rc={rc} {s.value}")

# --- allocations under test ---------------------------------------------------------------
p_drv = ctypes.c_void_p(); chk(mu.muMemAllocHost(ctypes.byref(p_drv), N), "muMemAllocHost")   # driver
buf_reg = ctypes.create_string_buffer(N)                                                        # plain + register
p_reg = ctypes.c_void_p(buf_reg.raw and ctypes.addressof(buf_reg) or 0)
chk(mu.muMemHostRegister(p_reg, N, 0), "muMemHostRegister")
buf_plain = ctypes.create_string_buffer(N); p_plain = ctypes.c_void_p(ctypes.addressof(buf_plain))

import mmap
pm = open("/proc/self/pagemap", "rb")
def pagemap_flags(addr, npages=4):
    """present(63) swapped(62) file(61) ... softdirty(55). Returns first npages' flag words."""
    pm.seek((addr // 4096) * 8); raw = pm.read(8 * npages)
    return [int.from_bytes(raw[i*8:(i+1)*8], "little") for i in range(npages)]

print(f"host={os.uname().nodename} MiB={MiB}")
for name, p in (("driver", p_drv.value), ("registered", p_reg.value), ("plain", p_plain.value)):
    fl = pagemap_flags(p)
    present = all(f >> 63 & 1 for f in fl)
    softdirty = any(f >> 55 & 1 for f in fl)
    print(f"  T2 pagemap {name:10s} present={present} softdirty={softdirty} raw0=0x{fl[0]:x}")

# --- T1: read bandwidth vs stride -------------------------------------------------------------
src = {n: ctypes.string_at for n in ()}
def rd_bandwidth(addr, stride, nbytes=64 << 20):
    """sum bytes at [addr, addr+stride, ...) until nbytes touched; returns MiB/s."""
    n = nbytes // stride
    arr = (ctypes.c_uint8 * stride).from_address(addr)
    t0 = time.perf_counter(); s = 0
    for i in range(n):
        s += ctypes.c_uint8.from_address(addr + i * stride).value
    dt = time.perf_counter() - t0
    return (n * stride) / MiB / dt, s
print("  T1 read MiB/s (64 MiB touched)   stride=1B   stride=64B  stride=4096B")
for name, p in (("driver", p_drv.value), ("registered", p_reg.value), ("plain", p_plain.value)):
    r = [rd_bandwidth(p, st)[0] for st in (1, 64, 4096)]
    print(f"     {name:10s} {r[0]:>10.0f} {r[1]:>12.0f} {r[2]:>12.0f}")

# --- T1b: small-buffer read (fits in L2) -- UC/WC memory is NOT cached, so this stays slow -----
def rd_small(addr, nbytes, reps=2000):
    t0 = time.perf_counter()
    for _ in range(reps):
        ctypes.string_at(addr, nbytes)
    dt = time.perf_counter() - t0
    return (nbytes * reps) / MiB / dt
print("  T1b 64KiB buffer, 2000 reps (MiB/s) -- cached RAM >> 10000, UC/WC stays ~200")
for name, p in (("driver", p_drv), ("registered", p_reg), ("plain", p_plain)):
    print(f"     {name:10s} {rd_small(p.value, 64 << 10):>10.0f}")

# --- T3: NUMA locality -------------------------------------------------------------------------
try:
    nodes = sorted(int(x) for x in os.listdir("/sys/devices/system/node") if x.startswith("node") and x[4:].isdigit())
    print(f"  T3 NUMA nodes: {nodes}  (current cpu allowed: {len(os.sched_getaffinity(0))} cpus)")
    for node in nodes:
        cpus = [int(c) for c in open(f"/sys/devices/system/node/node{node}/cpulist").read().strip().split(",")[0].split("-")]
        cpulist = set()
        for part in open(f"/sys/devices/system/node/node{node}/cpulist").read().strip().split(","):
            a, _, b = part.partition("-"); cpulist.update(range(int(a), int(b or a) + 1))
        os.sched_setaffinity(0, cpulist)
        r_drv = rd_bandwidth(p_drv.value, 64)[0]; r_plain = rd_bandwidth(p_plain.value, 64)[0]
        print(f"     pinned node{node}: driver={r_drv:.0f}  plain={r_plain:.0f}  ratio={r_plain/r_drv:.1f}x")
except Exception as e:
    print(f"  T3 skipped: {type(e).__name__} {e}")
os.sched_setaffinity(0, set(range(os.cpu_count())))

# --- T5: GPU reads the same buffer (is the memory itself slow, or only the CPU path?) ----------
q = ctypes.c_void_p(); chk(mu.muMemAlloc(ctypes.byref(q), N), "muMemAlloc")
chk(mu.muMemcpy(q, p_drv, N, 4), "muMemcpy H2D")   # 4 = HostToDevice
chk(mu.muMemcpy(p_drv, q, N, 3), "muMemcpy D2H")   # 3 = DeviceToHost
chk(mu.muCtxSynchronize(), "sync")
def gpu_read_mibs(host_p):
    chk(mu.muMemcpy(q, host_p, N, 4), "H2D"); chk(mu.muCtxSynchronize(), "sync")
    t0 = time.perf_counter(); chk(mu.muMemcpy(q, host_p, N, 4), "H2D"); chk(mu.muCtxSynchronize(), "sync")
    return MiB / (time.perf_counter() - t0) / 1024
print(f"  T5 GPU-read (H2D) GiB/s  driver={gpu_read_mibs(p_drv):.1f}  plain={gpu_read_mibs(p_plain):.1f}")

mu.muMemFreeHost(p_drv); mu.muMemFreeHost(p_reg) if False else None; mu.muMemHostUnregister(p_reg); mu.muMemFree(q); mu.muCtxDestroy(ctx)
