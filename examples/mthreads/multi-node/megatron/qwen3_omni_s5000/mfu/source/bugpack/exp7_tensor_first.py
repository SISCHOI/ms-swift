#!/usr/bin/env python3
"""EXP7 -- the last variable. repro_minimal (passes) creates its P2P tensors BEFORE the barrier;
exp6 (fails) creates them AFTER. Does touching the device before barrier() prevent the hang?
    MODE=tensor_first  : create a tensor on the device -> barrier -> p2p -> allreduce
    MODE=barrier_first : barrier -> create tensor -> p2p -> allreduce
Nothing sets the device. Same on MUSA (mccl) and CUDA (nccl) via BACKEND.
"""
import os, sys, time
from datetime import timedelta
import torch
import torch.distributed as dist
BACKEND = os.environ.get("BACKEND", "mccl")
try: import torch_musa  # noqa: F401
except Exception: pass
RANK = int(os.environ["RANK"]); WORLD = int(os.environ["WORLD_SIZE"]); MODE = os.environ.get("MODE", "barrier_first")
DEV = "musa" if BACKEND == "mccl" else "cuda"
sync = lambda: getattr(torch, DEV).synchronize()
cur = lambda: getattr(torch, DEV).current_device()
def say(m): print(f"[{time.strftime('%H:%M:%S')}] rank={RANK} {m}", flush=True); sys.stdout.flush()
say(f"backend={BACKEND} MODE={MODE} current={cur()}")
dist.init_process_group(backend=BACKEND, init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
                        world_size=WORLD, rank=RANK, timeout=timedelta(seconds=40))
if MODE == "tensor_first":
    snd = torch.randn((32 << 20) // 2, dtype=torch.bfloat16, device=DEV); rcv = torch.empty_like(snd)
    say(f"tensor created before barrier: {snd.device} current={cur()}")
    dist.barrier(); sync(); say("after barrier")
else:
    dist.barrier(); sync(); say(f"after barrier current={cur()}")
    snd = torch.randn((32 << 20) // 2, dtype=torch.bfloat16, device=DEV); rcv = torch.empty_like(snd)
    say(f"tensor created after barrier: {snd.device} current={cur()}")
t0 = time.time()
if RANK == 0: a = dist.isend(snd, 1); b = dist.irecv(rcv, 1)
else:         b = dist.irecv(rcv, 0); a = dist.isend(snd, 0)
a.wait(); b.wait(); sync()
say(f"after p2p wall={time.time()-t0:.3f}s")
x = torch.ones(1 << 19, dtype=torch.float32, device=DEV) * (RANK + 1)
dist.all_reduce(x); sync()
say(f"after allreduce ok={bool(torch.all(x == 3.0).item())}")
dist.barrier(); say("DONE"); dist.destroy_process_group()
