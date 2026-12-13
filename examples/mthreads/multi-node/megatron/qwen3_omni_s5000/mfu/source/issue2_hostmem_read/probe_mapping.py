#!/usr/bin/env python3
"""ISSUE 2 T7 -- is the slow driver memory physically different, or only mapped differently?
Compares the VMA the kernel reports for the driver allocation vs a plain one, and tests whether the
slowness follows the PHYSICAL page (would persist across a different virtual mapping) or the VMA.
  A) /proc/self/smaps VmFlags for both ranges
  B) fork() a child that maps the same physical pages via /proc/<pid>/mem? (not possible) -> instead:
     remap_file_pages / mmap(/dev/mem) are out; so test the page itself with a second process
     reading it through a SHARED mapping created BEFORE allocation is not available.
  C) Practical discriminator: does the slow read come from a *NUMA-remote* node? Pin the reading
     thread to each socket and compare. (T3 in the previous probe had a parsing bug; fixed here.)
"""
import ctypes, os, sys, time, re
MiB = 1 << 20
mu = ctypes.CDLL("libmusa.so.1"); mu.muInit(0)
d = ctypes.c_int(); mu.muDeviceGet(ctypes.byref(d), int(os.environ.get("MUSA_DEVICE", "0")))
ctx = ctypes.c_void_p(); mu.muCtxCreate(ctypes.byref(ctx), 0, d); mu.muCtxSetCurrent(ctx)
def chk(rc, w):
    if rc: s = ctypes.c_char_p(); mu.muGetErrorString(rc, ctypes.byref(s)); raise SystemExit(f"{w} rc={rc} {s.value}")
N = 64 * MiB
p_drv = ctypes.c_void_p(); chk(mu.muMemAllocHost(ctypes.byref(p_drv), N), "AllocHost")
buf = ctypes.create_string_buffer(N); p_plain = ctypes.c_void_p(ctypes.addressof(buf))
for p in (p_drv.value, p_plain.value): ctypes.string_at(p, N)
print(f"host={os.uname().nodename}")

# A) smaps VmFlags
def vma_flags(addr):
    with open("/proc/self/smaps") as f:
        txt = f.read()
    for block in txt.split("\n\n"):
        m = re.match(r"^([0-9a-f]+)-([0-9a-f]+)", block)
        if m and int(m.group(1), 16) <= addr < int(m.group(2), 16):
            fl = re.search(r"VmFlags:\s*(.*)", block)
            rss = re.search(r"Rss:\s*(\d+)", block); ker = re.search(r"KernelPageSize:\s*(\d+)", block)
            name = re.search(r"^\S+\s+\S+\s+\S+\s+\S+\s+\S+\s+\S+\s+(\S*)", block, re.M)
            return (fl.group(1) if fl else "?", rss.group(1) if rss else "?", ker.group(1) if ker else "?")
    return ("not-found", "?", "?")
for name, p in (("driver", p_drv.value), ("plain", p_plain.value)):
    fl, rss, ker = vma_flags(p)
    print(f"  A) smaps {name:6s} rss={rss}kB kernelsz={ker} VmFlags={fl}")

def rd(addr, n):
    best = 0
    for _ in range(3):
        t0 = time.perf_counter(); ctypes.string_at(addr, n); best = max(best, n / MiB / (time.perf_counter() - t0))
    return best

# C) NUMA pinning
def cpus_of(node):
    s = open(f"/sys/devices/system/node/node{node}/cpulist").read().strip(); out = set()
    for part in s.split(","):
        a, _, b = part.partition("-"); out.update(range(int(a), int(b or a) + 1))
    return out
nodes = sorted(int(x[4:]) for x in os.listdir("/sys/devices/system/node") if re.match(r"node\d+$", x))
print(f"  C) NUMA nodes={nodes}  gpu0 numa_node=$(cat /sys/bus/pci/devices/0000:03:00.0/numa_node 2>/dev/null)" if False else f"  C) NUMA nodes={nodes}")
gpu_node = open("/sys/bus/pci/devices/0000:03:00.0/numa_node").read().strip() if os.path.exists("/sys/bus/pci/devices/0000:03:00.0/numa_node") else "?"
print(f"     GPU0 numa_node={gpu_node}")
for node in nodes:
    try:
        os.sched_setaffinity(0, cpus_of(node))
        a = rd(p_drv.value, 16 * MiB); b = rd(p_plain.value, 16 * MiB)
        print(f"     pinned node{node}: driver={a:>8.0f} MiB/s  plain={b:>8.0f}  ratio={b/a:.1f}x")
    except Exception as e:
        print(f"     node{node}: {type(e).__name__}")
# which NUMA node do the pages live on?
def page_node(addr):
    # /proc/self/numa_maps gives N0=/N1= per VMA
    with open("/proc/self/numa_maps") as f:
        for line in f:
            m = re.match(r"^([0-9a-f]+)", line)
            if m and int(m.group(1), 16) <= addr:
                # numa_maps is address-sorted; keep last range start <= addr
                best = line
    return best
os.sched_setaffinity(0, set(range(os.cpu_count())))
for name, p in (("driver", p_drv.value), ("plain", p_plain.value)):
    print(f"     numa_maps {name:6s}: {page_node(p).strip()[:110]}")
mu.muMemFreeHost(p_drv); mu.muCtxDestroy(ctx)
