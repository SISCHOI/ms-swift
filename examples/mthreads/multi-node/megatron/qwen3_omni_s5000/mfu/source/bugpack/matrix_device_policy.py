#!/usr/bin/env python3
"""CONTROLLED MATRIX -- one variable at a time. Same body everywhere; only the device policy differs.

    POLICY=none        : never call set_device; tensors on current ("musa")        -> guess path
    POLICY=set_rank    : set_device(RANK); tensors on current ("musa")             -> repro_minimal SETDEV=1
    POLICY=set_0       : set_device(0) on both; tensors on current ("musa")
    POLICY=set_rank_t  : set_device(RANK); tensors on explicit "musa:RANK"
    POLICY=set_0_t     : set_device(0) on both; tensors on explicit "musa:0"
timeout and everything else are identical across policies.
"""
import os, sys, time
from datetime import timedelta
import torch
import torch.distributed as dist
try: import torch_musa  # noqa: F401
except Exception: pass
RANK = int(os.environ["RANK"]); WORLD = int(os.environ["WORLD_SIZE"]); POLICY = os.environ["POLICY"]
def say(m): print(f"[{time.strftime('%H:%M:%S')}] rank={RANK} {m}", flush=True); sys.stdout.flush()

if POLICY == "set_rank":    torch.musa.set_device(RANK)
elif POLICY == "set_0":     torch.musa.set_device(0)
elif POLICY == "set_rank_t": torch.musa.set_device(RANK)
elif POLICY == "set_0_t":   torch.musa.set_device(0)
cur = torch.musa.current_device()
if POLICY.endswith("_t"):
    TD = f"musa:{RANK if POLICY == 'set_rank_t' else 0}"
else:
    TD = "musa"
say(f"POLICY={POLICY} current_device={cur} tensor_device={TD}")
dist.init_process_group(backend="mccl", init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
                        world_size=WORLD, rank=RANK, timeout=timedelta(seconds=60))
snd = torch.randn((32 << 20) // 2, dtype=torch.bfloat16, device=TD); rcv = torch.empty_like(snd)
dist.barrier(); torch.musa.synchronize(); t0 = time.time()
if RANK == 0: a = dist.isend(snd, 1); b = dist.irecv(rcv, 1)
else:         b = dist.irecv(rcv, 0); a = dist.isend(snd, 0)
a.wait(); b.wait(); torch.musa.synchronize()
say(f"after p2p wall={time.time()-t0:.3f}s")
x = torch.ones(1 << 19, dtype=torch.float32, device=TD) * (RANK + 1)
dist.all_reduce(x); torch.musa.synchronize()
say(f"after allreduce ok={bool(torch.all(x == 3.0).item())}")
dist.barrier(); say("DONE"); dist.destroy_process_group()
