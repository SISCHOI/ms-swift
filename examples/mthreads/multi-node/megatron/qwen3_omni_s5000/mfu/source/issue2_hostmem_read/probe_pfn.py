#!/usr/bin/env python3
"""ISSUE 2 T8 -- where do the PHYSICAL pages of the driver allocation live?
Reads /proc/self/pagemap (needs the process to own the pages; PFN is visible to unprivileged users
since 4.0 only for own pages when CAP_SYS_ADMIN is absent PFN is zeroed -- we report what we get),
then checks each physical frame against /sys/kernel/debug/... if available, else against the NUMA
node ranges in /sys/devices/system/node/node*/meminfo? (no address ranges there) -> use
/sys/firmware/memmap or /proc/iomem if readable. Prints raw PFNs so the comparison is explicit.
Also times the read of the SAME driver buffer before and after a GPU memcpy touches it (does the GPU
side "warm" it for the CPU?).
"""
import ctypes, os, time
MiB = 1 << 20
mu = ctypes.CDLL("libmusa.so.1"); mu.muInit(0)
d = ctypes.c_int(); mu.muDeviceGet(ctypes.byref(d), int(os.environ.get("MUSA_DEVICE", "0")))
ctx = ctypes.c_void_p(); mu.muCtxCreate(ctypes.byref(ctx), 0, d); mu.muCtxSetCurrent(ctx)
def chk(rc, w):
    if rc: s = ctypes.c_char_p(); mu.muGetErrorString(rc, ctypes.byref(s)); raise SystemExit(f"{w} rc={rc} {s.value}")
N = 16 * MiB
p_drv = ctypes.c_void_p(); chk(mu.muMemAllocHost(ctypes.byref(p_drv), N), "AllocHost")
buf = ctypes.create_string_buffer(N); p_plain = ctypes.c_void_p(ctypes.addressof(buf))
ctypes.string_at(p_drv.value, N); ctypes.string_at(p_plain.value, N)
print(f"host={os.uname().nodename}  uid={os.getuid()}")
pm = open("/proc/self/pagemap", "rb")
def pfns(addr, n=6):
    out = []
    for i in range(n):
        pm.seek((addr // 4096 + i * 1024) * 8)   # sample every 4 MiB
        w = int.from_bytes(pm.read(8), "little"); out.append((w >> 63 & 1, w & ((1 << 55) - 1)))
    return out
for name, p in (("driver", p_drv.value), ("plain", p_plain.value)):
    s = pfns(p); print(f"  {name:6s} present={[x[0] for x in s]} pfn={[hex(x[1]) for x in s]}")
try:
    print("  /proc/iomem System RAM ranges:"); 
    for l in open("/proc/iomem"):
        if "System RAM" in l or "RAM" in l.split(":")[-1]: print("    ", l.strip())
except Exception as e: print("  /proc/iomem:", e)
# does a GPU touch change the CPU read speed?
def rd(addr, n):
    best = 0
    for _ in range(3):
        t0 = time.perf_counter(); ctypes.string_at(addr, n); best = max(best, n / MiB / (time.perf_counter() - t0))
    return best
q = ctypes.c_void_p(); chk(mu.muMemAlloc(ctypes.byref(q), N), "Alloc")
print(f"  CPU read driver BEFORE gpu touch : {rd(p_drv.value, 8*MiB):.0f} MiB/s")
chk(mu.muMemcpy(q, p_drv, N, 4), "H2D"); chk(mu.muCtxSynchronize(), "sync")
print(f"  CPU read driver AFTER  gpu H2D   : {rd(p_drv.value, 8*MiB):.0f} MiB/s")
chk(mu.muMemcpy(p_drv, q, N, 3), "D2H"); chk(mu.muCtxSynchronize(), "sync")
print(f"  CPU read driver AFTER  gpu D2H   : {rd(p_drv.value, 8*MiB):.0f} MiB/s")
mu.muMemFreeHost(p_drv); mu.muMemFree(q); mu.muCtxDestroy(ctx)
