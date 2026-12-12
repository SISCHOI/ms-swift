#!/usr/bin/env python3
"""Minimal reproducer: ProcessGroupNCCL / ProcessGroupMCCL deadlock when no device is bound and a
barrier() precedes the first P2P op across machines.

Root cause (PyTorch upstream; ProcessGroupMCCL is the same code ported):
  barrier()            picks the device with guessDeviceId()  -> globalRank() % localDeviceCount_
  pointToPoint() / collective() pick the device with tensor.device() -> current device (unset == 0)
On rank 1 of a 2-machine job those disagree (1 vs 0), so the barrier communicator and the P2P
communicator live on two different cards and the next collective never matches.

Trigger (all required):
  1. two ranks on TWO machines (single machine / loopback does not trigger)
  2. no set_device() before init_process_group and no device_id passed
  3. dist.barrier() is called before the first P2P send/recv
  4. a P2P op (isend/irecv) is issued, then a collective on the default group

Result on BOTH backends (NCCL 2.28.9 / MCCL 2.11.4): rank 1 dies with
  "[1] is setting up ... communicator and retrieving UniqueId from [0] via c10d key-value store
   by key '1', but store->get('1') got error: wait timeout"
and rank 0 is killed by the watchdog inside the following allreduce. P2P round trip before the hang
is ~175 ms (comm went wrong) versus ~63 ms when it works.

Verified 3/3 on each: no device -> hang; set_device(LOCAL_RANK) -> pass. Same file, both backends.

Run (two machines, no torchrun):
  machine A:  RANK=0 WORLD_SIZE=2 MASTER_ADDR=<A> MASTER_PORT=29517 BACKEND=nccl|mccl python repro_minimal.py
  machine B:  RANK=1 ... python repro_minimal.py
  SETDEV=0 (default) reproduces; SETDEV=1 or EAGER=1 applies the workaround.
"""
import os, sys, time
from datetime import timedelta
import torch
import torch.distributed as dist
try:
    import torch_musa  # noqa: F401
except Exception:
    pass

BACKEND = os.environ.get("BACKEND", "nccl")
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
