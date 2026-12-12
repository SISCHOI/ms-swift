#!/usr/bin/env python3
"""EXP8 -- why does repro_minimal pass where exp7 fails? Two remaining differences, toggled separately.
    PRE_CUR=1  : call current_device() BEFORE init_process_group (repro_minimal does not; exp7 does)
    TIMEOUT    : init timeout seconds (repro_minimal=120, exp7=40)
    DEV_OBJ=1  : construct torch.device(f"{DEV}:{RANK}") before init without set_device (repro_minimal does)
Body otherwise identical to exp7 barrier_first. Run the 2x2 and find the flip.
"""
import os, sys, time
from datetime import timedelta
import torch
import torch.distributed as dist
BACKEND = os.environ.get("BACKEND", "nccl")
try: import torch_musa  # noqa: F401
except Exception: pass
RANK = int(os.environ["RANK"]); WORLD = int(os.environ["WORLD_SIZE"])
PRE_CUR = os.environ.get("PRE_CUR", "0") == "1"; DEV_OBJ = os.environ.get("DEV_OBJ", "0") == "1"
TMO = int(os.environ.get("TIMEOUT", "40"))
DEV = "musa" if BACKEND == "mccl" else "cuda"
sync = lambda: getattr(torch, DEV).synchronize()
cur = lambda: getattr(torch, DEV).current_device()
def say(m): print(f"[{time.strftime('%H:%M:%S')}] rank={RANK} {m}", flush=True); sys.stdout.flush()
if DEV_OBJ:
    dev = torch.device(f"{DEV}:{RANK}")      # constructed, NOT set
if PRE_CUR:
    say(f"PRE_CUR current={cur()}")
say(f"backend={BACKEND} PRE_CUR={PRE_CUR} DEV_OBJ={DEV_OBJ} TIMEOUT={TMO}")
dist.init_process_group(backend=BACKEND, init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
                        world_size=WORLD, rank=RANK, timeout=timedelta(seconds=TMO))
dist.barrier(); sync()
snd = torch.randn((32 << 20) // 2, dtype=torch.bfloat16, device=DEV); rcv = torch.empty_like(snd)
if RANK == 0: a = dist.isend(snd, 1); b = dist.irecv(rcv, 1)
else:         b = dist.irecv(rcv, 0); a = dist.isend(snd, 0)
a.wait(); b.wait(); sync()
say(f"after p2p wall=ok")
x = torch.ones(1 << 19, dtype=torch.float32, device=DEV) * (RANK + 1)
dist.all_reduce(x); sync()
say(f"after allreduce ok={bool(torch.all(x == 3.0).item())}")
dist.barrier(); say("DONE"); dist.destroy_process_group()
