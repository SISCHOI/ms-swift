#!/usr/bin/env python3
"""Bisect WHY probe_layerB.py hung but repro_minimal.py passes. Same backend/order/machines.
Variants (V=):
  0  = repro_minimal.py behaviour: separate send/recv buffers, barrier between p2p and allreduce   (expected PASS)
  1  = same buffer for send and recv (as layerB did), barrier kept
  2  = separate buffers, NO barrier between p2p and allreduce (as layerB did)
  3  = same buffer AND no barrier  (== probe_layerB.py exactly)                                    (expected FAIL if repro is real)
  4  = separate buffers, barrier, but irecv posted BEFORE isend (order swap)
RANK=.. V=0..4 ORDER=p2p_first python probe_bisect.py
"""
import os, sys, time
from datetime import timedelta
import torch
import torch.distributed as dist
BACKEND = os.environ.get("BACKEND", "mccl"); V = int(os.environ.get("V", "0"))
RANK = int(os.environ["RANK"]); WORLD = int(os.environ["WORLD_SIZE"])
try: import torch_musa  # noqa: F401
except Exception: pass
DEV = {"mccl": "musa", "nccl": "cuda"}[BACKEND]
def say(m): print(f"[{time.strftime('%H:%M:%S')}] rank={RANK} {m}", flush=True)
dev = torch.device(f"{DEV}:{RANK}"); getattr(torch, DEV).set_device(dev)
dist.init_process_group(backend=BACKEND, init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
                        world_size=WORLD, rank=RANK, timeout=timedelta(seconds=60))
say(f"after init V={V}")
peer = 1 - RANK
same = V in (1, 3); nobar = V in (2, 3); swap = V == 4
snd = torch.randn((32 << 20) // 2, dtype=torch.bfloat16, device=DEV)
rcv = snd if same else torch.empty_like(snd)
dist.barrier(); getattr(torch, DEV).synchronize()
t0 = time.perf_counter()
if RANK == 0:
    ops = [dist.irecv(rcv, peer), dist.isend(snd, peer)] if swap else [dist.isend(snd, peer), dist.irecv(rcv, peer)]
else:
    ops = [dist.isend(snd, peer), dist.irecv(rcv, peer)] if swap else [dist.irecv(rcv, peer), dist.isend(snd, peer)]
for op in ops: op.wait()
getattr(torch, DEV).synchronize()
say(f"after p2p rtt_ms={(time.perf_counter()-t0)*1e3:.2f}")
if not nobar:
    dist.barrier(); getattr(torch, DEV).synchronize()
x = torch.ones(1 << 19, dtype=torch.float32, device=DEV) * (RANK + 1)
dist.all_reduce(x); getattr(torch, DEV).synchronize()
say(f"after allreduce ok={bool(torch.all(x == 3.0).item())}")
dist.barrier(); say("DONE"); dist.destroy_process_group()
