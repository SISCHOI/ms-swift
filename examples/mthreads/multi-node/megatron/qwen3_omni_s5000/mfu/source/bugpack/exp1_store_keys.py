#!/usr/bin/env python3
"""EXPERIMENT 1 -- observe the store directly. No inference from log text.

rank 0 OWNS the TCPStore that backs init_method=tcp://. After init we enumerate its keys via the
underlying store, then run the P2P and enumerate again, so the sequence of keys rank 0 actually
`set` is recorded from the store itself. rank 1 lists what it is able to `get`.

Everything printed here is read from the store object, not from log strings.
    RANK=0|1 SETDEV=0|1 python exp1_store_keys.py
"""
import os, sys, time
from datetime import timedelta
import torch
import torch.distributed as dist
import torch.distributed.distributed_c10d as c10d
try: import torch_musa  # noqa: F401
except Exception: pass
RANK = int(os.environ["RANK"]); WORLD = int(os.environ["WORLD_SIZE"]); SETDEV = os.environ.get("SETDEV", "0") == "1"
DEV = "musa"
def say(m): print(f"[{time.strftime('%H:%M:%S')}] rank={RANK} {m}", flush=True); sys.stdout.flush()

dev = torch.device(f"{DEV}:0")
if SETDEV: torch.musa.set_device(dev)
dist.init_process_group(backend="mccl", init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
                        world_size=WORLD, rank=RANK, timeout=timedelta(seconds=45))
store = c10d._get_default_store()
say(f"after init store_type={type(store).__name__}")

def keys():
    try:
        ks = store.store_keys() if hasattr(store, "store_keys") else None
    except Exception as e:
        ks = f"ERR {type(e).__name__}: {e}"
    return ks

say(f"KEYS after init: {keys()}")
# ---- the P2P (lazy comm creation) ----
snd = torch.randn((32 << 20) // 2, dtype=torch.bfloat16, device=DEV); rcv = torch.empty_like(snd)
dist.barrier(); torch.musa.synchronize()
t0 = time.perf_counter()
if RANK == 0: a = dist.isend(snd, 1); b = dist.irecv(rcv, 1)
else:         b = dist.irecv(rcv, 0); a = dist.isend(snd, 0)
a.wait(); b.wait(); torch.musa.synchronize()
say(f"after p2p rtt={(time.perf_counter()-t0)*1e3:.2f}ms")
say(f"KEYS after p2p: {keys()}")
# ---- what does each rank think the NEXT collective key is? Probe the store for candidate keys ----
for k in ["0", "1", "2", "3"]:
    try:
        v = store.get(k)
        say(f"  store.get('{k}') -> {len(v)} bytes")
    except Exception as e:
        say(f"  store.get('{k}') -> {type(e).__name__}")
# ---- the allreduce that hangs ----
say("entering allreduce")
x = torch.ones(1 << 19, dtype=torch.float32, device=DEV) * (RANK + 1)
dist.all_reduce(x); torch.musa.synchronize()
say(f"after allreduce ok={bool(torch.all(x == 3.0).item())}")
say(f"KEYS after allreduce: {keys()}")
dist.barrier(); say("DONE"); dist.destroy_process_group()
