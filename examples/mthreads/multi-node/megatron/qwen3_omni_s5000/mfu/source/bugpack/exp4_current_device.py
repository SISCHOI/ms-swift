#!/usr/bin/env python3
"""EXP4 -- does barrier() change the process's current device as a side effect?
Print torch.musa.current_device() before init, after init, after barrier, and after p2p.
If barrier leaves current device = guessDeviceId()'s answer, then the tensor created after it lands
on a different card than the one collective() will later pick.  POLICY=none only.
"""
import os, sys, time
from datetime import timedelta
import torch
import torch.distributed as dist
try: import torch_musa  # noqa: F401
except Exception: pass
RANK = int(os.environ["RANK"]); WORLD = int(os.environ["WORLD_SIZE"])
def say(m): print(f"[{time.strftime('%H:%M:%S')}] rank={RANK} CURDEV {m}", flush=True); sys.stdout.flush()
cur = lambda: torch.musa.current_device()
say(f"before init current={cur()}")
dist.init_process_group(backend="mccl", init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
                        world_size=WORLD, rank=RANK, timeout=timedelta(seconds=40))
say(f"after init current={cur()}")
dist.barrier(); torch.musa.synchronize()
say(f"after barrier current={cur()}")
t = torch.zeros(1, device="musa")
say(f"after barrier, new tensor('musa').device={t.device}")
snd = torch.randn((32 << 20) // 2, dtype=torch.bfloat16, device="musa"); rcv = torch.empty_like(snd)
say(f"p2p buffers on {snd.device}; current={cur()}")
if RANK == 0: a = dist.isend(snd, 1); b = dist.irecv(rcv, 1)
else:         b = dist.irecv(rcv, 0); a = dist.isend(snd, 0)
a.wait(); b.wait(); torch.musa.synchronize()
say(f"after p2p current={cur()}")
x = torch.ones(1 << 19, dtype=torch.float32, device="musa") * (RANK + 1)
say(f"allreduce tensor on {x.device}")
dist.barrier(); say("DONE (stopped before the hanging allreduce)"); dist.destroy_process_group()
