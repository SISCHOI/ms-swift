#!/usr/bin/env python3
"""EXP5 -- is the trigger "rank1 must use dev 1" or "the two ranks must not share a PCI slot (busId)?
Explicit set_device on both ranks, different device pairs:
    DEVS=0,0   -> both on busId 3000  (same slot)         expected: hang if busId collision is the cause
    DEVS=0,1   -> 3000 / 24000       (different slot)     expected: pass
    DEVS=0,2   -> 3000 / 44000       (different slot)     expected: pass if ANY different slot works
    DEVS=1,0   -> 24000 / 3000       (different slot)     expected: pass
Nothing is guessed; set_device is always called. RANK=0|1 DEVS=a,b python exp5_busid.py
"""
import os, sys, time
from datetime import timedelta
import torch
import torch.distributed as dist
try: import torch_musa  # noqa: F401
except Exception: pass
RANK = int(os.environ["RANK"]); WORLD = int(os.environ["WORLD_SIZE"])
DEVS = [int(x) for x in os.environ.get("DEVS", "0,1").split(",")]
MY = DEVS[RANK]
def say(m): print(f"[{time.strftime('%H:%M:%S')}] rank={RANK} {m}", flush=True); sys.stdout.flush()
torch.musa.set_device(MY)
say(f"DEVS={DEVS} using musa:{MY}")
dist.init_process_group(backend="mccl", init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
                        world_size=WORLD, rank=RANK, timeout=timedelta(seconds=40))
snd = torch.randn((32 << 20) // 2, dtype=torch.bfloat16, device=f"musa:{MY}"); rcv = torch.empty_like(snd)
dist.barrier(); torch.musa.synchronize(); t0 = time.time()
if RANK == 0: a = dist.isend(snd, 1); b = dist.irecv(rcv, 1)
else:         b = dist.irecv(rcv, 0); a = dist.isend(snd, 0)
a.wait(); b.wait(); torch.musa.synchronize()
say(f"after p2p wall={time.time()-t0:.3f}s")
x = torch.ones(1 << 19, dtype=torch.float32, device=f"musa:{MY}") * (RANK + 1)
dist.all_reduce(x); torch.musa.synchronize()
say(f"after allreduce ok={bool(torch.all(x == 3.0).item())}")
dist.barrier(); say("DONE"); dist.destroy_process_group()
