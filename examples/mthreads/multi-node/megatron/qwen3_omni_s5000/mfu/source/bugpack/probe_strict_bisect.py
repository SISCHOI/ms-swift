#!/usr/bin/env python3
"""Strict bisect between repro_minimal.py (PASS) and probe_layerB.py (FAIL).
Same file, same setup, same driver. SWITCH selects which body pieces come from which probe.
    S=setup from repro_minimal (set_device(RANK) before init)   L=setup from layerB (no set_device)
    P=p2p body from repro_minimal (separate bufs, barrier after) B=p2p body from layerB (same buf, no barrier after)
    A=allreduce from repro_minimal (expected=3)                 X=allreduce from layerB (expected=WORLD, i.e. wrong)
e.g. SWITCH=SPA (all repro, should PASS), SWITCH=LBX (all layerB, should FAIL), SWITCH=SBX ...
"""
import os, sys, time
from datetime import timedelta
import torch
import torch.distributed as dist
SW = os.environ.get("SWITCH") or os.environ.get("V") or "SPA"; assert len(SW) == 3
BACKEND = "mccl"; RANK = int(os.environ["RANK"]); WORLD = int(os.environ["WORLD_SIZE"])
try: import torch_musa  # noqa: F401
except Exception: pass
DEV = "musa"
def say(m): print(f"[{time.strftime('%H:%M:%S')}] rank={RANK} {m}", flush=True); sys.stdout.flush()

if SW[0] == "S":
    dev = torch.device(f"{DEV}:{RANK}"); getattr(torch, DEV).set_device(dev)
dist.init_process_group(backend=BACKEND, init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
                        world_size=WORLD, rank=RANK, timeout=timedelta(seconds=120))
say(f"after init SWITCH={SW}")
peer = 1 - RANK

if SW[1] == "P":   # repro_minimal body
    snd = torch.randn((32 << 20) // 2, dtype=torch.bfloat16, device=DEV); rcv = torch.empty_like(snd)
    dist.barrier(); getattr(torch, DEV).synchronize(); t0 = time.perf_counter()
    if RANK == 0: a = dist.isend(snd, peer); b = dist.irecv(rcv, peer)
    else:         b = dist.irecv(rcv, peer); a = dist.isend(snd, peer)
    a.wait(); b.wait(); getattr(torch, DEV).synchronize(); say(f"p2p rtt={(time.perf_counter()-t0)*1e3:.2f}")
    dist.barrier(); getattr(torch, DEV).synchronize()
else:             # layerB body
    buf = torch.randn((32 << 20) // 2, dtype=torch.bfloat16, device=DEV)
    dist.barrier(); getattr(torch, DEV).synchronize(); t0 = time.perf_counter()
    if RANK < peer: a = dist.isend(buf, peer); b = dist.irecv(buf, peer)
    else:           b = dist.irecv(buf, peer); a = dist.isend(buf, peer)
    a.wait(); b.wait(); getattr(torch, DEV).synchronize(); say(f"p2p rtt={(time.perf_counter()-t0)*1e3:.2f}")

x = torch.ones(1 << 19, dtype=torch.float32, device=DEV) * (RANK + 1)
dist.all_reduce(x); getattr(torch, DEV).synchronize()
say(f"allreduce got={x[0].item()} ok={bool(torch.all(x == 3.0).item())}")
dist.barrier(); say("DONE"); dist.destroy_process_group()
