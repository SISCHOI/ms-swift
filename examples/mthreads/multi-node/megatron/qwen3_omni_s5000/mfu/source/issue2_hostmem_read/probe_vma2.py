#!/usr/bin/env python3
"""Allocate driver memory + plain memory, then exec smaps_at.sh on each address so the VMA flags
are read by awk from /proc/<pid>/smaps of THIS live process (addresses printed first)."""
import ctypes, os, subprocess, sys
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
print(f"host={os.uname().nodename}")
here = os.path.dirname(os.path.abspath(__file__))
for name, p in (("driver", p_drv.value), ("plain", p_plain.value)):
    print(f"--- {name} @ {p:x}")
    subprocess.run(["bash", os.path.join(here, "smaps_at.sh"), f"{p:x}"])
mu.muMemFreeHost(p_drv); mu.muCtxDestroy(ctx)
