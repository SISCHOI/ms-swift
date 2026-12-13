"""Host-side probe: cacheability of the memory muMemAllocHost returns (driver API through ctypes).

Extends probe_hostalloc_ctypes.py (same 256 MiB read / write / mlock numbers, same calls) with:
  * which libmusa is loaded (path, sha256) and the driver API version (muDriverGetVersion);
  * the VMA behind the pointer (/proc/self/smaps): backing file, kernel page size, VmFlags;
  * CPU read bandwidth versus buffer size (64 KiB .. 64 MiB). Cacheable memory is much faster
    while the buffer fits in L2/L3; an uncached (WC/UC) mapping stays slow at every size.
    Plain malloc memory of the same sizes is measured the same way as the in-process baseline.

No container and no root needed. Env: DEV (device ordinal, default 0), MUSA_LIB (libmusa path).
"""

import ctypes
import hashlib
import os
import re
import sys
import time

MB = 1 << 20
def_mb = int(sys.argv[1]) if len(sys.argv) > 1 else 256
nbytes = def_mb * MB
DEV = int(os.environ.get("DEV", "0"))
LIB = os.environ.get("MUSA_LIB", "/usr/lib/x86_64-linux-gnu/libmusa.so.1")
PAGE = os.sysconf("SC_PAGE_SIZE")

lib = ctypes.CDLL(LIB)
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


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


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


def read_rep(ptr, n, reps, rounds=3):
    best = 1e9
    for _ in range(rounds):
        t0 = time.perf_counter()
        for _ in range(reps):
            ctypes.string_at(ptr, n)
        best = min(best, (time.perf_counter() - t0) / reps)
    return n / best / MB


def write_bw(ptr, n, rounds=3):
    best = 1e9
    for _ in range(rounds):
        t0 = time.perf_counter()
        ctypes.memset(ptr, 1, n)
        best = min(best, time.perf_counter() - t0)
    return n / best / MB


HEAD = re.compile(r"^([0-9a-f]+)-([0-9a-f]+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s*(.*)$")
KEEP = ("Rss", "AnonHugePages", "KernelPageSize", "MMUPageSize", "THPeligible", "VmFlags")


def vma_info(ptr):
    page = ptr & ~(PAGE - 1)
    cur = res = None
    with open("/proc/self/smaps") as fh:
        for line in fh:
            m = HEAD.match(line)
            if m:
                start, end = int(m.group(1), 16), int(m.group(2), 16)
                cur = {"size": end - start, "prot": m.group(3), "off": m.group(4),
                       "dev": m.group(5), "ino": m.group(6), "path": m.group(7) or "-"} \
                    if start <= page < end else None
                if cur is not None:
                    res = cur
                continue
            if cur is not None:
                k = line.split(":", 1)[0]
                if k in KEEP:
                    cur[k] = line.split(":", 1)[1].strip()
    return res


def fmt_vma(v):
    if not v:
        return "VMA not found"
    return (f"{v['size'] // MB}MiB prot={v['prot']} off={v['off']} dev={v['dev']} ino={v['ino']} "
            f"path={v['path']} kpsize={v.get('KernelPageSize')} THPelig={v.get('THPeligible')} "
            f"flags=[{v.get('VmFlags')}]")


def report(tag, ptr, n=nbytes, mlock=True):
    print(f"[{tag}] CPU read {read_bw(ptr, n):9.0f} MiB/s | CPU write {write_bw(ptr, n):9.0f} MiB/s")
    if mlock:
        r = libc.mlock(ctypes.c_void_p(ptr), ctypes.c_size_t(n))
        print(f"[{tag}] mlock rc={r} errno={ctypes.get_errno()} -> {status()}")
        print(f"[{tag}] after mlock: read {read_bw(ptr, n):9.0f} MiB/s")


class DrvAlloc:
    """muMemAllocHost / muMemFreeHost."""

    def __call__(self, n):
        p = ctypes.c_void_p()
        rc = lib.muMemAllocHost(ctypes.byref(p), ctypes.c_size_t(n))
        return (p.value, p) if (rc == 0 and p.value) else (None, None)

    def free(self, handle):
        lib.muMemFreeHost(handle)


class PlainAlloc:
    """Ordinary malloc-backed memory (kept alive by the handle until freed)."""

    def __call__(self, n):
        buf = ctypes.create_string_buffer(n)
        return ctypes.addressof(buf), buf

    def free(self, handle):
        del handle


def scaling(tag, allocator):
    """Read bandwidth versus buffer size (an uncached mapping does not speed up when the buffer is small)."""
    cells = []
    for label, n in (("64KiB", 64 * 1024), ("1MiB", MB), ("16MiB", 16 * MB), ("64MiB", 64 * MB)):
        ptr, handle = allocator(n)
        if not ptr:
            cells.append(f"{label}=alloc-fail")
            continue
        r = read_rep(ptr, n, max(3, (8 * MB) // n))
        cells.append(f"{label}={r:.0f}")
        if label == "64KiB":
            print(f"  {tag} 64KiB vma: {fmt_vma(vma_info(ptr))}")
        allocator.free(handle)
    print(f"  {tag} read MiB/s by size: " + "  ".join(cells))


print("host:", os.uname().nodename)
print("kernel:", os.uname().release, "| driver:", open("/proc/driver/musa/version").read().strip())
print("libmusa:", LIB, os.path.getsize(LIB), "bytes sha256[:16] =", sha256(LIB), "| real:", os.path.realpath(LIB))
ver = ctypes.c_int(0)
try:
    rc = lib.muDriverGetVersion(ctypes.byref(ver))
    print(f"muDriverGetVersion rc={rc} api={ver.value}")
except AttributeError:
    print("muDriverGetVersion: symbol not present")
print("muInit:", lib.muInit(0))

cnt = ctypes.c_int()
rc = lib.muDeviceGetCount(ctypes.byref(cnt))
dev = CUdevice(0)
rc = lib.muDeviceGet(ctypes.byref(dev), DEV)
ctx = CUcontext()
rc = lib.muCtxCreate(ctypes.byref(ctx), 0, dev)
print(f"device ordinal {DEV}: muDeviceGet rc={rc}, muCtxCreate rc={rc}; count={cnt.value}")


def drv_alloc(n):
    p = ctypes.c_void_p()
    rc = lib.muMemAllocHost(ctypes.byref(p), ctypes.c_size_t(n))
    return p if (rc == 0 and p.value) else None


def drv_free(p):
    lib.muMemFreeHost(p)


# 1) the driver's own host allocation (same calls as probe_hostalloc_ctypes.py)
drv = DrvAlloc()
p = ctypes.c_void_p()
rc = lib.muMemAllocHost(ctypes.byref(p), ctypes.c_size_t(nbytes))
print(f"muMemAllocHost({def_mb} MiB) rc={rc} ptr={p.value} status={status()}")
if rc == 0 and p.value:
    print(f"  vma: {fmt_vma(vma_info(p.value))}")
    report("muMemAllocHost", p.value)
    lib.muMemFreeHost(p)
scaling("muMemAllocHost", drv)

# 2) register an ordinary buffer
buf = ctypes.create_string_buffer(nbytes)
addr = ctypes.addressof(buf)
rc = lib.muMemHostRegister(addr, ctypes.c_size_t(nbytes), 0)
print(f"muMemHostRegister rc={rc} status={status()}")
report("plain+register", addr)
if rc == 0:
    lib.muMemHostUnregister(addr)

# 3) plain memory as the baseline
report("plain", addr)
scaling("plain      ", PlainAlloc())
