#!/usr/bin/env python3
"""Step-by-step: where does the default 16-rank group stop initialising under torchrun P8?
Each step prints its own line, so the log shows the last step that completed."""
import os, sys, time
from datetime import timedelta
import torch, torch.distributed as dist

rank = int(os.environ["RANK"]); world = int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
def say(msg):
    if rank in (0, 1, 8, 9): print(f"STEP rank={rank} {msg}", flush=True)

say("before init")
dist.init_process_group(backend="nccl", timeout=timedelta(seconds=60))
say("after init_process_group")
x = torch.ones(1 << 19, dtype=torch.float32, device="cuda")
dist.all_reduce(x); torch.cuda.synchronize()
say(f"after allreduce ok={bool(torch.all(x == world).item())}")
dist.barrier(); say("after barrier")
half = world // 2
peer = (rank + half) % world if rank < half else (rank - half) % world
buf = torch.randn(32 << 19, dtype=torch.bfloat16, device="cuda")   # 64 MiB worth of elements? no: 32M elems*2B=64MiB
buf = torch.randn(16 << 20, dtype=torch.bfloat16, device="cuda")   # 32 MiB
# variant 1: no tags, like last night's working probe
dist.barrier(); t0 = time.perf_counter()
if rank < half:
    a = dist.isend(buf, peer); b = dist.irecv(buf, peer)
else:
    b = dist.irecv(buf, peer); a = dist.isend(buf, peer)
a.wait(); b.wait(); torch.cuda.synchronize()
say(f"variant1 (no tag, WORLD) rtt={(time.perf_counter()-t0)*1e3:.2f}ms")
# variant 2: with tags
dist.barrier(); t0 = time.perf_counter()
a = dist.isend(buf, peer, tag=1); b = dist.irecv(buf, peer, tag=2)
a.wait(); b.wait(); torch.cuda.synchronize()
say(f"variant2 (tags, WORLD) rtt={(time.perf_counter()-t0)*1e3:.2f}ms")
# variant 3: 2-rank subgroup
pg = dist.new_group(ranks=[min(rank, peer), max(rank, peer)])
say("after new_group")
dist.barrier(group=pg); t0 = time.perf_counter()
a = dist.isend(buf, peer, group=pg); b = dist.irecv(buf, peer, group=pg)
a.wait(); b.wait(); torch.cuda.synchronize()
say(f"variant3 (2-rank subgroup) rtt={(time.perf_counter()-t0)*1e3:.2f}ms")
dist.barrier(); say("done")
dist.destroy_process_group()
