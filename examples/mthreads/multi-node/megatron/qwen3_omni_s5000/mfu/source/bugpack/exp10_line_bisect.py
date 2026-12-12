#!/usr/bin/env python3
"""EXP10 -- line-by-line bisection from repro_minimal (PASSES) toward exp9 (FAILS).
Start from repro_minimal's exact body; STEP selects ONE mutation at a time.
    STEP=0  : verbatim repro_minimal body (control, expect PASS)
    STEP=1  : + sys.stdout.flush() in say()
    STEP=2  : + call current_device() before init (exp9's say line prints it)
    STEP=3  : + print a line AFTER barrier (exp9 does; repro_minimal does not)
    STEP=4  : + timeout 40 instead of 120
    STEP=5  : + use literal peer 1/0 instead of `peer` variable
    STEP=6  : + allreduce check against 3.0 instead of sum(range())
    STEP=7  : everything above together (== exp9 before-mode, expect FAIL)
"""
import os, sys, time
from datetime import timedelta
import torch
import torch.distributed as dist
BACKEND = os.environ.get("BACKEND", "nccl")
try: import torch_musa  # noqa: F401
except Exception: pass
RANK = int(os.environ["RANK"]); WORLD = int(os.environ["WORLD_SIZE"]); STEP = int(os.environ.get("STEP", "0"))
DEV = "musa" if BACKEND == "mccl" else "cuda"
def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] rank={RANK} {m}", flush=True)
    if STEP >= 1: sys.stdout.flush()
say(f"backend={BACKEND} STEP={STEP}")
if STEP >= 2: say(f"current={getattr(torch, DEV).current_device()}")
dev = torch.device(f"{DEV}:{RANK}")
kw = dict(backend=BACKEND, init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
          world_size=WORLD, rank=RANK, timeout=timedelta(seconds=40 if STEP >= 4 else 120))
dist.init_process_group(**kw)
say("after init")
peer = 1 - RANK
snd = torch.randn((32 << 20) // 2, dtype=torch.bfloat16, device=DEV)
rcv = torch.empty_like(snd)
dist.barrier(); getattr(torch, DEV).synchronize()
if STEP >= 3: say(f"after barrier current={getattr(torch, DEV).current_device()}")
t0 = time.perf_counter()
if STEP >= 5:
    if RANK == 0: a = dist.isend(snd, 1); b = dist.irecv(rcv, 1)
    else:         b = dist.irecv(rcv, 0); a = dist.isend(snd, 0)
else:
    if RANK == 0: a = dist.isend(snd, peer); b = dist.irecv(rcv, peer)
    else:         b = dist.irecv(rcv, peer); a = dist.isend(snd, peer)
a.wait(); b.wait(); getattr(torch, DEV).synchronize()
say(f"p2p rtt_ms={(time.perf_counter()-t0)*1e3:.2f}")
x = torch.ones(1 << 19, dtype=torch.float32, device=DEV) * (RANK + 1)
dist.all_reduce(x); getattr(torch, DEV).synchronize()
exp = 3.0 if STEP >= 6 else float(sum(range(1, WORLD + 1)))
say(f"allreduce ok={bool(torch.all(x == exp).item())}")
dist.barrier(); say("DONE"); dist.destroy_process_group()
