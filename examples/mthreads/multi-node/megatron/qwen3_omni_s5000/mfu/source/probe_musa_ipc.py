"""Can two processes on this MUSA stack share one device buffer (IPC), the way the RoCE-pairs
transport needs?

The design under test (from the R74 report): the training process keeps its own MCCL on Socket for
EP/DP collectives and *never opens IB*; a dedicated worker process per GPU pair opens a two-rank
MCCL RoCE communicator and moves data straight into/out of device buffers that the training process
allocated. That requires device-memory IPC between the two processes.

Probes, in order of preference:
  1. torch.musa IPC surface (does torch_musa implement the CUDA-style IPC API at all?)
  2. tensor.share_memory_() on a MUSA tensor, then read it from a forked child
  3. explicit ctypes route through libmusart musaIpcGetMemHandle / musaIpcOpenMemHandle
"""
import ctypes
import ctypes.util
import multiprocessing as mp
import os

import torch
import torch_musa  # noqa: F401

dev = torch.device("musa:0")
torch.musa.set_device(0)
print("torch", torch.__version__, "torch_musa", torch_musa.__version__)
ipc_names = [n for n in dir(torch.musa) if "ipc" in n.lower() or "Ipc" in n]
print("torch.musa IPC surface:", ipc_names)
print("reductions has MUSA share hook:",
      [n for n in dir(torch.multiprocessing.reductions) if "musa" in n.lower() or "cuda" in n.lower()][:8])

# 2) share_memory_ on a MUSA tensor
a = torch.zeros(1024, device=dev)
try:
    a.share_memory_()
    print("share_memory_ on MUSA tensor: ok")
    shared_ok = True
except Exception as exc:  # noqa: BLE001
    print("share_memory_ on MUSA tensor failed:", repr(exc)[:200])
    shared_ok = False

# 3) libmusart symbols
cands = ["libmusart.so", "libmusart.so.1", "libmusa.so", "libmusart.so.2"]
found = None
for c in cands:
    try:
        found = ctypes.CDLL(c)
        print("loaded", c)
        break
    except OSError:
        continue
if found is None:
    for d in ("/usr/local/musa/lib", "/usr/lib/x86_64-linux-gnu", "/opt/musa/lib"):
        for name in ("libmusart.so", "libmusart.so.1"):
            p = os.path.join(d, name)
            if os.path.exists(p):
                try:
                    found = ctypes.CDLL(p)
                    print("loaded", p)
                    break
                except OSError as exc:
                    print("load failed", p, exc)
        if found is not None:
            break
for sym in ("musaIpcGetMemHandle", "musaIpcOpenMemHandle", "musaMemGetAddressRange"):
    print(f"{sym} present:", bool(found and getattr(found, sym, None)))

# 4) child reads the parent's MUSA buffer through fork inheritance (same process address space
#    mapping after fork is not valid for device memory, so this is the negative control)
if shared_ok:
    def child(buf):
        try:
            buf.fill_(7.0)
            torch.musa.synchronize()
            print("child wrote into the shared MUSA tensor: ok")
        except Exception as exc:  # noqa: BLE001
            print("child write failed:", repr(exc)[:160])

    p = mp.get_context("fork").Process(target=child, args=(a,))
    p.start(); p.join(30)
    print("parent sees value after child:", float(a[0].item()))
