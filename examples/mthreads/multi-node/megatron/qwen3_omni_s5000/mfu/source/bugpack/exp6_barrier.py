#!/usr/bin/env python3
"""EXP6 -- is the barrier() before the P2P a required part of the trigger?
    MODE=with_barrier   : barrier -> p2p -> allreduce        (what every probe so far did)
    MODE=no_barrier     : p2p -> allreduce                   (nothing creates a guess-device comm first)
Nothing sets the device. If no_barrier passes, the trigger is "barrier builds a comm on the guessed
device, then P2P builds another on current device". RANK=0|1 MODE=... python exp6_barrier.py
"""
import os, sys, time
from datetime import timedelta
import torch
import torch.distributed as dist
try: import torch_musa  # noqa: F401
except Exception: pass
RANK = int(os.environ["RANK"]); WORLD = int(os.environ["WORLD_SIZE"]); MODE = os.environ.get("MODE", "with_barrier")
def say(m): print(f"[{time.strftime('%H:%M:%S')}] rank={RANK} {m}", flush=True); sys.stdout.flush()
say(f"MODE={MODE} current={torch.musa.current_device()}")
dist.init_process_group(backend="mccl", init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
                        world_size=WORLD, rank=RANK, timeout=timedelta(seconds=40))
if MODE == "with_barrier":
    dist.barrier(); torch.musa.synchronize(); say("after barrier")
# no barrier: use a store-based rendezvous instead so both sides enter the P2P together
else:
    dist.monitored_barrier(timeout=timedelta(seconds=30), wait_all=True) if False else None
    time.sleep(8 if RANK == 0 else 2)
snd = torch.randn((32 << 20) // 2, dtype=torch.bfloat16, device="musa"); rcv = torch.empty_like(snd)
t0 = time.time()
if RANK == 0: a = dist.isend(snd, 1); b = dist.irecv(rcv, 1)
else:         b = dist.irecv(rcv, 0); a = dist.isend(snd, 0)
a.wait(); b.wait(); torch.musa.synchronize()
say(f"after p2p wall={time.time()-t0:.3f}s")
x = torch.ones(1 << 19, dtype=torch.float32, device="musa") * (RANK + 1)
dist.all_reduce(x); torch.musa.synchronize()
say(f"after allreduce ok={bool(torch.all(x == 3.0).item())}")
dist.barrier(); say("DONE"); dist.destroy_process_group()
