#!/usr/bin/env python3
"""Layer D -- the fix check. Same body as layer A/B, but init_process_group gets `device_id=...`,
which puts torch into eager-initialisation mode (the documented way to avoid lazy 2-rank comm creation
for unbatched P2P). If p2p_first now passes on BOTH platforms, the defect is confirmed to be the lazy
init path and this is the workaround.

    RANK=... ORDER=p2p_first BACKEND=... EAGER=1 python probe_layerD.py   (plain python, tcp://)
"""
import os, sys, time
from datetime import timedelta
import torch
import torch.distributed as dist

BACKEND = os.environ.get("BACKEND", "nccl"); ORDER = os.environ.get("ORDER", "p2p_first")
EAGER = os.environ.get("EAGER", "1") == "1"
RANK = int(os.environ["RANK"]); WORLD = int(os.environ["WORLD_SIZE"])
try:
    import torch_musa  # noqa: F401
except Exception:
    pass
DEV = "musa" if BACKEND == "mccl" else "cuda"

def say(m): print(f"STEP rank={RANK} t={time.strftime('%H:%M:%S')} {m}", flush=True); sys.stdout.flush()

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

dev = torch.device(f"{DEV}:0")
getattr(torch, DEV).set_device(dev)
say(f"backend={BACKEND} order={ORDER} eager={EAGER} torch={torch.__version__} entering init")
kw = dict(backend=BACKEND, init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
          world_size=WORLD, rank=RANK, timeout=timedelta(seconds=120))
if EAGER:
    kw["device_id"] = dev
dist.init_process_group(**kw)
say("after init_process_group")
peer = 1 - RANK
if ORDER == "ar_first":
    say(f"after allreduce ok={allreduce()}"); say(f"after p2p rtt_ms={p2p(peer):.2f}")
else:
    say(f"after p2p rtt_ms={p2p(peer):.2f}"); say(f"after allreduce ok={allreduce()}")
dist.barrier(); say("DONE"); dist.destroy_process_group()
