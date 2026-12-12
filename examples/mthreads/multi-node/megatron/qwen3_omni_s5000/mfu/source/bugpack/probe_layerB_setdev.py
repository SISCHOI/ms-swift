#!/usr/bin/env python3
"""Layer B -- same probe body, but NO torchrun: plain python processes, env-driven rendezvous.
Isolates torchrun (elastic agent) from torch.distributed (ProcessGroup) as the layer that breaks.

    RANK=0|1 WORLD_SIZE=2 MASTER_ADDR=... MASTER_PORT=... ORDER=... BACKEND=... python probe_layerB.py
Uses init_method=tcp:// so no torchrun agent, no c10d store rendezvous, no elastic.
"""
import os, sys, time
from datetime import timedelta
import torch
import torch.distributed as dist

BACKEND = os.environ.get("BACKEND", "nccl"); ORDER = os.environ.get("ORDER", "ar_first")
RANK = int(os.environ["RANK"]); WORLD = int(os.environ["WORLD_SIZE"])
try:
    import torch_musa  # noqa: F401
except Exception:
    pass
DEV = "musa" if BACKEND == "mccl" else "cuda"
if os.environ.get("SETDEV", "0") == "1":
    getattr(torch, DEV).set_device(torch.device(f"{DEV}:0"))   # THE ONLY CHANGE vs probe_layerB_orig

def say(msg): print(f"STEP rank={RANK} t={time.strftime('%H:%M:%S')} {msg}", flush=True); sys.stdout.flush()

def p2p(peer, n_mib=32):
    buf = torch.randn((n_mib << 20) // 2, dtype=torch.bfloat16, device=DEV)
    dist.barrier(); getattr(torch, DEV).synchronize()
    t0 = time.perf_counter()
    if RANK < peer: a = dist.isend(buf, peer); b = dist.irecv(buf, peer)
    else:           b = dist.irecv(buf, peer); a = dist.isend(buf, peer)
    a.wait(); b.wait(); getattr(torch, DEV).synchronize()
    return (time.perf_counter() - t0) * 1e3

def allreduce():
    x = torch.ones(1 << 19, dtype=torch.float32, device=DEV) * (RANK + 1)
    dist.all_reduce(x); getattr(torch, DEV).synchronize()
    return bool(torch.all(x == WORLD).item())

say(f"backend={BACKEND} order={ORDER} plain-python (no torchrun) entering init")
dist.init_process_group(backend=BACKEND, init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
                        world_size=WORLD, rank=RANK, timeout=timedelta(seconds=120))
say("after init_process_group")
peer = 1 - RANK
if ORDER == "ar_first":
    ok = allreduce(); say(f"after allreduce ok={ok}")
    say(f"after p2p rtt_ms={p2p(peer):.2f}")
else:
    say(f"after p2p rtt_ms={p2p(peer):.2f}")
    ok = allreduce(); say(f"after allreduce ok={ok}")
dist.barrier(); say("DONE"); dist.destroy_process_group()
