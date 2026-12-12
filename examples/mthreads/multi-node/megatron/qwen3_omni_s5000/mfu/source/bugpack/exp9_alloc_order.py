#!/usr/bin/env python3
"""EXP9 -- exact trigger. The ONLY variable: is the P2P buffer allocated BEFORE or AFTER barrier()?
    MODE=before : allocate snd/rcv -> barrier -> p2p(uses them) -> allreduce     (repro_minimal's order)
    MODE=after  : barrier -> allocate snd/rcv -> p2p -> allreduce                 (every failing probe's order)
    MODE=after_reuse : allocate before, barrier, then allocate a THROWAWAY tensor, p2p with the old buffers
                       (tests whether ANY allocation after barrier is enough, even an unused one)
Nothing sets the device. Same body otherwise.
"""
import os, sys, time
from datetime import timedelta
import torch
import torch.distributed as dist
BACKEND = os.environ.get("BACKEND", "nccl")
try: import torch_musa  # noqa: F401
except Exception: pass
RANK = int(os.environ["RANK"]); WORLD = int(os.environ["WORLD_SIZE"]); MODE = os.environ.get("MODE", "after")
DEV = "musa" if BACKEND == "mccl" else "cuda"
sync = lambda: getattr(torch, DEV).synchronize()
cur = lambda: getattr(torch, DEV).current_device()
def say(m): print(f"[{time.strftime('%H:%M:%S')}] rank={RANK} {m}", flush=True); sys.stdout.flush()
say(f"backend={BACKEND} MODE={MODE} current={cur()}")
dist.init_process_group(backend=BACKEND, init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
                        world_size=WORLD, rank=RANK, timeout=timedelta(seconds=40))
if MODE in ("before", "after_reuse"):
    snd = torch.randn((32 << 20) // 2, dtype=torch.bfloat16, device=DEV); rcv = torch.empty_like(snd)
    say(f"snd allocated BEFORE barrier on {snd.device}")
dist.barrier(); sync(); say(f"after barrier current={cur()}")
if MODE == "after":
    snd = torch.randn((32 << 20) // 2, dtype=torch.bfloat16, device=DEV); rcv = torch.empty_like(snd)
    say(f"snd allocated AFTER barrier on {snd.device}")
elif MODE == "after_reuse":
    junk = torch.empty(1, device=DEV); say(f"throwaway allocated AFTER barrier on {junk.device} (p2p uses old buffers)")
if RANK == 0: a = dist.isend(snd, 1); b = dist.irecv(rcv, 1)
else:         b = dist.irecv(rcv, 0); a = dist.isend(snd, 0)
a.wait(); b.wait(); sync()
say("after p2p")
x = torch.ones(1 << 19, dtype=torch.float32, device=DEV) * (RANK + 1)
dist.all_reduce(x); sync()
say(f"after allreduce ok={bool(torch.all(x == 3.0).item())}")
dist.barrier(); say("DONE"); dist.destroy_process_group()
