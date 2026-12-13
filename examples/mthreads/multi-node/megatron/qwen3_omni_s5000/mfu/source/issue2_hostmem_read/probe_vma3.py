#!/usr/bin/env python3
"""Allocate driver + plain memory, then read /proc/self/smaps line by line with plain integer
comparison to find the VMA containing each address. Prints header + the fields that carry caching
and IO attributes (VmFlags io/pf, KernelPageSize, THPeligible, ProtectionKey)."""
import ctypes, os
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

lines = open("/proc/self/smaps").read().splitlines()
def find(addr):
    i = 0; res = []
    while i < len(lines):
        parts = lines[i].split()
        if len(parts) >= 5 and "-" in parts[0] and parts[1] in ("rw", "r", "rw-s", "r-xs", "rwxs", "rs", "rws"):
            lo_s, hi_s = parts[0].split("-"); lo, hi = int(lo_s, 16), int(hi_s, 16)
            if lo <= addr < hi:
                res.append(lines[i])
                j = i + 1
                while j < len(lines) and not (len(lines[j].split()) >= 5 and "-" in lines[j].split()[0]):
                    k = lines[j].split(":")[0]
                    if k in ("Rss", "Pss", "KernelPageSize", "MMUPageSize", "VmFlags", "THPeligible", "ProtectionKey", "AnonHugePages", "Locked"):
                        res.append("      " + lines[j].strip())
                    j += 1
                return res
            i += 1
        else:
            i += 1
    return ["  (VMA not found)"]
for name, p in (("driver", p_drv.value), ("plain", p_plain.value)):
    print(f"--- {name} @ {p:x}")
    for l in find(p): print("  " + l if not l.startswith("      ") else l)
mu.muMemFreeHost(p_drv); mu.muCtxDestroy(ctx)
