"""Host-side measurement of the driver's pinned-host-memory path (no container required).

Why this exists: on driver 3.3.8, torch's pin_memory buffers read at ~70 MiB/s from the CPU while
writes run at ~27 GB/s (write-combined mapping); on 3.3.10 the same buffers read at ~2.9 GB/s. To
decide whether that is a driver defect or something specific to one machine, the same driver call
has to be measured on a fresh host, including hosts whose docker daemon has no mthreads runtime.

It drives the MUSA driver API directly through ctypes: init, pick device, create context, then
muMemAllocHost (the driver's host allocation, same path torch uses) and muMemHostRegister (the
register-existing-buffer path), measuring CPU read/write bandwidth and whether the pages get locked.

Usage: python3 probe_hostalloc_ctypes.py [MiB]
"""

import ctypes
import os
import sys
import time

MB = 1 << 20
size_mb = int(sys.argv[1]) if len(sys.argv) > 1 else 256
nbytes = size_mb * MB

lib = ctypes.CDLL("/usr/lib/x86_64-linux-gnu/libmusa.so.1")
libc = ctypes.CDLL("libc.so.6", use_errno=True)

CUdevice = ctypes.c_int
CUcontext = ctypes.c_void_p

lib.muInit.argtypes = [ctypes.c_uint]
lib.muDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
lib.muDeviceGet.argtypes = [ctypes.POINTER(CUdevice), ctypes.c_int]
lib.muCtxCreate.argtypes = [ctypes.POINTER(CUcontext), ctypes.c_uint, CUdevice]
lib.muMemAllocHost.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
lib.muMemFreeHost.argtypes = [ctypes.c_void_p]
lib.muMemHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
lib.muMemHostUnregister.argtypes = [ctypes.c_void_p]
for f in ("muInit", "muDeviceGetCount", "muDeviceGet", "muCtxCreate", "muMemAllocHost",
          "muMemFreeHost", "muMemHostRegister", "muMemHostUnregister"):
    getattr(lib, f).restype = ctypes.c_int


def status():
    out = {}
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith(("VmLck", "VmPin", "VmRSS")):
                out[line.split(":")[0]] = line.split(":")[1].strip()
    return out


def read_bw(ptr, n, rounds=3):
    best = 1e9
    for _ in range(rounds):
        t0 = time.perf_counter()
        ctypes.string_at(ptr, n)
        best = min(best, time.perf_counter() - t0)
    return n / best / MB


def write_bw(ptr, n, rounds=3):
    best = 1e9
    for _ in range(rounds):
        t0 = time.perf_counter()
        ctypes.memset(ptr, 1, n)
        best = min(best, time.perf_counter() - t0)
    return n / best / MB


def report(tag, ptr):
    print(f"[{tag}] CPU read {read_bw(ptr, nbytes):9.0f} MiB/s | CPU write {write_bw(ptr, nbytes):9.0f} MiB/s")
    r = libc.mlock(ptr, ctypes.c_size_t(nbytes))
    print(f"[{tag}] mlock rc={r} errno={ctypes.get_errno()} -> {status()}")
    print(f"[{tag}] after mlock: read {read_bw(ptr, nbytes):9.0f} MiB/s")


print("host:", os.uname().nodename)
print("driver:", open("/proc/driver/musa/version").read().strip())
print("muInit:", lib.muInit(0))

cnt = ctypes.c_int()
rc = lib.muDeviceGetCount(ctypes.byref(cnt))
print("muDeviceGetCount rc:", rc, "count:", cnt.value)
dev = CUdevice(0)
rc = lib.muDeviceGet(ctypes.byref(dev), 0)
print("muDeviceGet rc:", rc, "dev:", dev.value)
ctx = CUcontext()
rc = lib.muCtxCreate(ctypes.byref(ctx), 0, dev)
print("muCtxCreate rc:", rc, "ctx:", ctx.value)
print("status:", status())

# 1) the driver's own host allocation
p = ctypes.c_void_p()
rc = lib.muMemAllocHost(ctypes.byref(p), ctypes.c_size_t(nbytes))
print(f"muMemAllocHost({size_mb} MiB) rc={rc} ptr={p.value} status={status()}")
if rc == 0 and p.value:
    report("muMemAllocHost", p)
    lib.muMemFreeHost(p)

# 2) register an ordinary buffer (the path used when memory already exists)
buf = ctypes.create_string_buffer(nbytes)
addr = ctypes.addressof(buf)
rc = lib.muMemHostRegister(addr, ctypes.c_size_t(nbytes), 0)
print(f"muMemHostRegister rc={rc} status={status()}")
report("plain+register", addr)
if rc == 0:
    lib.muMemHostUnregister(addr)

# 3) plain memory as the baseline
report("plain", addr)
