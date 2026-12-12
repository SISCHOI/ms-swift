#!/usr/bin/env python3
"""EXPERIMENT 2 -- falsification. Is "rank 1 guessed GPU 1" the CAUSE or merely a symptom?

If guessing GPU 1 is what breaks it, then FORCING rank 1 onto GPU 1 (an explicit set_device, which
removes the guess path entirely but keeps the same device) must ALSO hang.
If it passes instead, the device index is not the cause and the guessDeviceId theory is wrong.

    RANK=0|1 FORCED_DEV=<index> python exp2_forced_device.py     (set_device is always called)
Rank 0 always uses the index given; rank 1 always uses the index given. Compare FORCED_DEV=0 vs 1.
"""
import os, sys, time
from datetime import timedelta
import torch
import torch.distributed as dist
try: import torch_musa  # noqa: F401
except Exception: pass
RANK = int(os.environ["RANK"]); WORLD = int(os.environ["WORLD_SIZE"])
FDEV = int(os.environ.get("FORCED_DEV", "0"))
DEV = "musa"
def say(m): print(f"[{time.strftime('%H:%M:%S')}] rank={RANK} {m}", flush=True); sys.stdout.flush()

ndev = torch.musa.device_count()
torch.musa.set_device(FDEV)
say(f"device_count={ndev} set_device({FDEV}) current={torch.musa.current_device()} "
    f"forcing this on BOTH ranks (no guessing path is taken)")
dist.init_process_group(backend="mccl", init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
                        world_size=WORLD, rank=RANK, timeout=timedelta(seconds=40))
snd = torch.randn((32 << 20) // 2, dtype=torch.bfloat16, device=f"{DEV}:{FDEV}"); rcv = torch.empty_like(snd)
dist.barrier(); torch.musa.synchronize(); t0 = time.time()
if RANK == 0: a = dist.isend(snd, 1); b = dist.irecv(rcv, 1)
else:         b = dist.irecv(rcv, 0); a = dist.isend(snd, 0)
a.wait(); b.wait(); torch.musa.synchronize()
say(f"after p2p wall={time.time()-t0:.3f}s")
x = torch.ones(1 << 19, dtype=torch.float32, device=f"{DEV}:{FDEV}") * (RANK + 1)
dist.all_reduce(x); torch.musa.synchronize()
say(f"after allreduce ok={bool(torch.all(x == 3.0).item())}")
dist.barrier(); say("DONE"); dist.destroy_process_group()
