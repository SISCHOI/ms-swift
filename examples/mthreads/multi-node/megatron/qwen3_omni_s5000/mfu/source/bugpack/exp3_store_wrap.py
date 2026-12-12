#!/usr/bin/env python3
"""EXP3 -- observe EVERY store key by wrapping the store with a Python logger.
torch.distributed lets you pass a custom `store=` to init_process_group. A Python subclass of dist.Store
is called from C++ on every set/get, so we print the exact key each rank writes and reads.
This is direct observation of the protocol; no guessing from timeouts.
    RANK=0|1 POLICY=... python exp3_store_wrap.py
"""
import os, sys, time
from datetime import timedelta
import torch
import torch.distributed as dist
from torch.distributed import TCPStore
try: import torch_musa  # noqa: F401
except Exception: pass
RANK = int(os.environ["RANK"]); WORLD = int(os.environ["WORLD_SIZE"]); POLICY = os.environ.get("POLICY", "none")
ADDR, PORT = os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"])
def say(m): print(f"[{time.strftime('%H:%M:%S')}] rank={RANK} STORE {m}", flush=True); sys.stdout.flush()

class LoggedStore(dist.Store):
    """Forward everything to a real TCPStore and log every key."""
    def __init__(self, inner):
        super().__init__()
        self._i = inner
    def set(self, key, value):    say(f"SET  {key!r} ({len(value)}B)"); return self._i.set(key, value)
    def get(self, key):           v = self._i.get(key); say(f"GET  {key!r} -> {len(v)}B"); return v
    def add(self, key, amount):   r = self._i.add(key, amount); say(f"ADD  {key!r} +{amount} -> {r}"); return r
    def compare_set(self, key, cur, new): r = self._i.compare_set(key, cur, new); say(f"CSET {key!r} -> {r}"); return r
    def wait(self, keys):         say(f"WAIT {list(keys)!r}"); return self._i.wait(keys)
    def delete_key(self, key):    say(f"DEL  {key!r}"); return self._i.delete_key(key)
    def set_timeout(self, s):     return self._i.set_timeout(s)
    @property
    def timeout(self): return self._i.timeout
    @timeout.setter
    def timeout(self, v): self._i.set_timeout(v)
    def num_keys(self):           return self._i.num_keys()

if POLICY == "set_rank": torch.musa.set_device(RANK)
elif POLICY == "set_0": torch.musa.set_device(0)
TD = "musa"
# the real store: rank 0 is the server, rank 1 is a client
real = TCPStore(host_name=ADDR, port=PORT, world_size=WORLD, is_master=(RANK == 0), wait_for_workers=False)
store = LoggedStore(real)
dist.init_process_group(backend="mccl", store=store, rank=RANK, world_size=WORLD, timeout=timedelta(seconds=45))
say("init done")
snd = torch.randn((32 << 20) // 2, dtype=torch.bfloat16, device=TD); rcv = torch.empty_like(snd)
dist.barrier(); torch.musa.synchronize()
say("pre-p2p")
if RANK == 0: a = dist.isend(snd, 1); b = dist.irecv(rcv, 1)
else:         b = dist.irecv(rcv, 0); a = dist.isend(snd, 0)
a.wait(); b.wait(); torch.musa.synchronize()
say("post-p2p")
x = torch.ones(1 << 19, dtype=torch.float32, device=TD) * (RANK + 1)
dist.all_reduce(x); torch.musa.synchronize()
say(f"post-allreduce ok={bool(torch.all(x == 3.0).item())}")
dist.barrier(); say("DONE"); dist.destroy_process_group()
