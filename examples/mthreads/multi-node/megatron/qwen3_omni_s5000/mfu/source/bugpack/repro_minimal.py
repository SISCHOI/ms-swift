#!/usr/bin/env python3
"""Minimal reproducer: torch_musa ProcessGroupMCCL deadlocks on lazy comm init when no device was set.

Trigger (all three required):
  1. two ranks on TWO machines, backend="mccl" over RoCE (loopback / single machine does NOT trigger)
  2. no torch.musa.set_device() before init_process_group  (torch logs "Guessing device ID ...")
  3. the first collective is a P2P send/recv, not an allreduce  (P2P forces lazy 2-rank comm creation)

Result on MUSA (MCCL 2.11.4, torch 2.9.0.post1, driver 3.3.10): rank 0 blocks in the following allreduce
for 120 s and dies with "unhandled system error"; rank 1 dies with
  "[1] is setting up MCCL communicator and retrieving McclUniqueId from [0] via c10d key-value store
   by key '1', but store->get('1') got error: wait timeout after 120000ms".
P2P round trip before the hang is ~175 ms (lazy init in progress) versus ~63 ms when it works.

NOT a PyTorch bug: the same file on CUDA/NCCL (H200 x2, NCCL 2.28.9, torch 2.9.1/2.8.0) passes with
OR without set_device (3/3 and 2/2). Upstream ProcessGroupNCCL survives the "Guessing device ID" path;
torch_musa's ProcessGroupMCCL does not.

Run (two machines, no torchrun):
  machine A:  RANK=0 WORLD_SIZE=2 MASTER_ADDR=<A> MASTER_PORT=29517 python repro_minimal.py   # hangs
  machine B:  RANK=1 WORLD_SIZE=2 MASTER_ADDR=<A> MASTER_PORT=29517 python repro_minimal.py   # times out
Fix: pass device_id=..., or call torch.musa.set_device() before init. SETDEV=1 / EAGER=1 select those.
"""
import os, sys, time
from datetime import timedelta
import torch
import torch.distributed as dist
try:
    import torch_musa  # noqa: F401
except Exception:
    pass

BACKEND = os.environ.get("BACKEND", "mccl")
RANK = int(os.environ["RANK"]); WORLD = int(os.environ["WORLD_SIZE"])
SETDEV = os.environ.get("SETDEV", "0") == "1"      # 0 = the failing case (no set_device)
EAGER = os.environ.get("EAGER", "0") == "1"        # 1 = workaround via device_id
DEV = {"mccl": "musa", "nccl": "cuda", "gloo": "cpu"}[BACKEND]

def say(m): print(f"[{time.strftime('%H:%M:%S')}] rank={RANK} {m}", flush=True)

dev = None
if DEV != "cpu":
    dev = torch.device(f"{DEV}:{RANK}")
    if SETDEV:
        getattr(torch, DEV).set_device(dev)

kw = dict(backend=BACKEND, init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
          world_size=WORLD, rank=RANK, timeout=timedelta(seconds=120))
if EAGER and dev is not None:
    kw["device_id"] = dev
say(f"init backend={BACKEND} setdev={SETDEV} eager={EAGER} torch={torch.__version__}")
dist.init_process_group(**kw)
say("after init")
peer = 1 - RANK

# first collective = P2P (this is what triggers lazy 2-rank comm creation)
snd = torch.randn((32 << 20) // 2, dtype=torch.bfloat16, device=DEV)
rcv = torch.empty_like(snd)
dist.barrier(); getattr(torch, DEV).synchronize()
t0 = time.perf_counter()
if RANK == 0: a = dist.isend(snd, peer); b = dist.irecv(rcv, peer)
else:         b = dist.irecv(rcv, peer); a = dist.isend(snd, peer)
a.wait(); b.wait(); getattr(torch, DEV).synchronize()
say(f"p2p rtt_ms={(time.perf_counter()-t0)*1e3:.2f}")     # ~175 ms = lazy init going wrong, ~63 ms = fine

# second collective on the default group: hangs here in the failing case
x = torch.ones(1 << 19, dtype=torch.float32, device=DEV) * (RANK + 1)
dist.all_reduce(x); getattr(torch, DEV).synchronize()
say(f"allreduce ok={bool(torch.all(x == float(sum(range(1, WORLD+1)))).item())}")
dist.barrier(); say("DONE"); dist.destroy_process_group()
