#!/usr/bin/env python3
"""Layer A probe -- identical on MUSA (mccl) and CUDA (nccl).

Order of first collective is the only variable:
    ORDER=ar_first : allreduce (initialises the group eagerly) then P2P send/recv
    ORDER=p2p_first: P2P send/recv first (forces torch's lazy 2-rank communicator), then allreduce
Each step prints STEP lines so the last completed step is visible even on failure.

Env: BACKEND=mccl|nccl  ORDER=ar_first|p2p_first
Run: torchrun --nnodes 2 --node_rank R --nproc_per_node N --master_addr A --master_port P probe_layerA.py
"""
import os, sys, time
from datetime import timedelta
import torch
import torch.distributed as dist

BACKEND = os.environ.get("BACKEND", "nccl")
ORDER = os.environ.get("ORDER", "ar_first")
try:
    import torch_musa  # noqa: F401  (no-op on CUDA hosts)
except Exception:
    pass
DEV = "musa" if BACKEND == "mccl" else "cuda"


def say(rank, msg):
    print(f"STEP rank={rank} t={time.strftime('%H:%M:%S')} {msg}", flush=True)
    sys.stdout.flush()


def p2p(rank, peer, n_mib=32):
    buf = torch.randn((n_mib << 20) // 2, dtype=torch.bfloat16, device=DEV)
    dist.barrier(); getattr(torch, DEV).synchronize()
    t0 = time.perf_counter()
    if rank < peer:
        a = dist.isend(buf, peer); b = dist.irecv(buf, peer)
    else:
        b = dist.irecv(buf, peer); a = dist.isend(buf, peer)
    a.wait(); b.wait(); getattr(torch, DEV).synchronize()
    return (time.perf_counter() - t0) * 1e3


def allreduce(rank, world):
    x = torch.ones(1 << 19, dtype=torch.float32, device=DEV) * (rank + 1)
    dist.all_reduce(x); getattr(torch, DEV).synchronize()
    return bool(torch.all(x == world).item())


def main():
    rank = int(os.environ["RANK"]); world = int(os.environ["WORLD_SIZE"])
    getattr(torch, DEV).set_device(int(os.environ.get("LOCAL_RANK", 0)))
    say(rank, f"backend={BACKEND} order={ORDER} torch={torch.__version__} entering init")
    dist.init_process_group(backend=BACKEND, timeout=timedelta(seconds=300))
    say(rank, "after init_process_group")
    half = world // 2
    peer = (rank + half) % world if rank < half else (rank - half) % world

    if ORDER == "ar_first":
        ok = allreduce(rank, world); say(rank, f"after allreduce ok={ok}")
        rtt = p2p(rank, peer); say(rank, f"after p2p rtt_ms={rtt:.2f}")
    else:
        rtt = p2p(rank, peer); say(rank, f"after p2p rtt_ms={rtt:.2f}")
        ok = allreduce(rank, world); say(rank, f"after allreduce ok={ok}")
    dist.barrier()
    say(rank, "DONE")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
