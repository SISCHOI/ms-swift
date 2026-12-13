#!/usr/bin/env python3
"""ISSUE 2 T7b -- read the kernel's own VMA flags for the driver allocation vs plain memory.
/proc/self/smaps_rollup is per-process; /proc/self/smaps is per-VMA and sorted by address, so find
the VMA containing each address by line-walking instead of splitting on blank lines (the previous
parser missed VMAs whose header line had no mapping name).
"""
import ctypes, os, re, sys
MiB = 1 << 20
mu = ctypes.CDLL("libmusa.so.1"); mu.muInit(0)
d = ctypes.c_int(); mu.muDeviceGet(ctypes.byref(d), int(os.environ.get("MUSA_DEVICE", "0")))
ctx = ctypes.c_void_p(); mu.muCtxCreate(ctypes.byref(ctx), 0, d); mu.muCtxSetCurrent(ctx)
def chk(rc, w):
    if rc: s = ctypes.c_char_p(); mu.muGetErrorString(rc, ctypes.byref(s)); raise SystemExit(f"{w} rc={rc} {s.value}")
N = 16 * MiB
p_drv = ctypes.c_void_p(); chk(mu.muMemAllocHost(ctypes.byref(p_drv), N), "AllocHost")
p_reg = ctypes.c_void_p(); chk(mu.muMemAllocHost(ctypes.byref(p_reg), N), "AllocHost2")
buf = ctypes.create_string_buffer(N); p_plain = ctypes.c_void_p(ctypes.addressof(buf))
ctypes.string_at(p_drv.value, N); ctypes.string_at(p_plain.value, N)
print(f"host={os.uname().nodename}")

def vma(addr):
    cur = None; out = {}
    with open("/proc/self/smaps") as f:
        for line in f:
            m = re.match(r"^([0-9a-f]+)-([0-9a-f]+)\s+(\S+)\s+\S+\s+\S+\s+\S+\s*(.*)$", line)
            if m:
                lo, hi = int(m.group(1), 16), int(m.group(2), 16)
                cur = (lo, hi, m.group(3), m.group(4).strip()); out = {}
                if lo <= addr < hi: out = {"hdr": line.strip()}
                continue
            if cur and cur[0] <= addr < cur[1]:
                k, _, v = line.partition(":")
                if k in ("Rss", "Pss", "KernelPageSize", "MMUPageSize", "VmFlags", "THPeligible", "ProtectionKey"):
                    out[k] = v.strip()
    return out
for name, p in (("driver", p_drv.value), ("driver2", p_reg.value), ("plain", p_plain.value)):
    v = vma(p)
    print(f"  {name:7s} {v.get('hdr','?')[:70]}")
    print(f"          rss={v.get('Rss','?')}kB kernelpage={v.get('KernelPageSize','?')}kB mmupage={v.get('MMUPageSize','?')}kB")
    print(f"          VmFlags: {v.get('VmFlags','?')}")
mu.muMemFreeHost(p_drv); mu.muMemFreeHost(p_reg); mu.muCtxDestroy(ctx)
