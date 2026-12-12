#!/usr/bin/env python3
"""EXP1b -- rank 0 opens the TCPStore SERVER itself (it is the tcp:// host) as a second client,
so keys can be listed with the real TCPStore API. Also timestamps every step on both ranks with a
common barrier so the P2P completion skew is measured, not inferred.
    RANK=0|1 SETDEV=0|1 python exp1b_tcpstore.py
"""
import os, sys, time
from datetime import timedelta
import torch
import torch.distributed as dist
from torch.distributed import TCPStore
try: import torch_musa  # noqa: F401
except Exception: pass
RANK = int(os.environ["RANK"]); WORLD = int(os.environ["WORLD_SIZE"]); SETDEV = os.environ.get("SETDEV", "0") == "1"
ADDR, PORT = os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"])
DEV = "musa"
def say(m): print(f"[{time.strftime('%H:%M:%S')}.{int(time.time()*1000)%1000:03d}] rank={RANK} {m}", flush=True); sys.stdout.flush()

dev = torch.device(f"{DEV}:0")
if SETDEV: torch.musa.set_device(dev)
dist.init_process_group(backend="mccl", init_method=f"tcp://{ADDR}:{PORT}", world_size=WORLD, rank=RANK,
                        timeout=timedelta(seconds=40))
# second handle to the SAME store, as a plain client. This torch (2.9) has no store_keys(); probe
# candidate keys individually with a short bounded get() and record EXISTS / MISSING / TIMEOUT.
ts = TCPStore(host_name=ADDR, port=PORT, world_size=1, is_master=False, wait_for_workers=False)
CAND = ["0", "1", "2", "3", "mccl:send_recv_0_1", "mccl:send_recv_1_0", "0:1", "1:0",
        "default_pg/0", "default_pg/1", "0//musa//0", "0//musa//1"]
def probe():
    out = {}
    for k in CAND:
        try:
            v = ts.get(k); out[k] = f"EXISTS({len(v)}B)"
        except Exception as e:
            out[k] = "MISSING" if "timeout" in str(e).lower() or "Timeout" in type(e).__name__ else type(e).__name__
    return out
def show(tag):
    for k, v in probe().items(): say(f"{tag} key '{k}': {v}")
dist.barrier(); say("T0 both-in-init"); show("T0")
snd = torch.randn((32 << 20) // 2, dtype=torch.bfloat16, device=DEV); rcv = torch.empty_like(snd)
dist.barrier(); torch.musa.synchronize(); say("T1 pre-p2p"); show("T1")
t0 = time.time()
if RANK == 0: a = dist.isend(snd, 1); b = dist.irecv(rcv, 1)
else:         b = dist.irecv(rcv, 0); a = dist.isend(snd, 0)
a.wait(); b.wait(); torch.musa.synchronize()
say(f"T2 post-p2p wall={time.time()-t0:.3f}s"); show("T2")
time.sleep(45)
say("T3 +45s"); show("T3")
dist.barrier(); say("DONE"); dist.destroy_process_group()
