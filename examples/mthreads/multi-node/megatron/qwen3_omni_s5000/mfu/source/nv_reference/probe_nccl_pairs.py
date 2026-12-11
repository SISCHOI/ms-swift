#!/usr/bin/env python3
"""Pair-vs-group on NCCL, torch-only, tags fixed (same tag on both sides of a pair, distinct per round).
One torchrun P8 job (16 ranks, 8/node). Inside it:
  group : isend/irecv on the default 16-rank group, rank i <-> i+8
  pairs : a 2-rank subgroup per same-index GPU pair (new_group)
Measures 32 MiB bidirectional round trip, median of ROUNDS after WARMUP, so first-connect cost is excluded."""
import json, os, statistics, time
from datetime import timedelta
import torch, torch.distributed as dist

SIZE = 16 << 20      # bf16 elements = 32 MiB
WARMUP, ROUNDS = 5, 20

def exchange(peer, group, base):
    buf = torch.randn(SIZE, dtype=torch.bfloat16, device="cuda")
    rtts = []
    for r in range(WARMUP + ROUNDS):
        dist.barrier(group=group); torch.cuda.synchronize()
        t0 = time.perf_counter()
        tag = base + r
        ops = [dist.isend(buf, peer, group=group, tag=tag), dist.irecv(buf, peer, group=group, tag=tag)]
        for op in ops: op.wait()
        torch.cuda.synchronize()
        rtts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(rtts[WARMUP:]), rtts[0]

def main():
    rank = int(os.environ["RANK"]); world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group(backend="nccl", timeout=timedelta(seconds=120))
    half = world // 2
    peer = (rank + half) % world if rank < half else (rank - half) % world

    g_med, g_first = exchange(peer, dist.group.WORLD, 0)
    pg = dist.new_group(ranks=[min(rank, peer), max(rank, peer)])
    p_med, p_first = exchange(peer, pg, 1000)

    b1 = SIZE * 2
    res = {"rank": rank,
           "group16_ms": round(g_med, 3), "group16_first_ms": round(g_first, 2),
           "group16_gbps": round(b1 / (g_med / 2e3) / 1e9, 2),
           "pair2_ms": round(p_med, 3), "pair2_first_ms": round(p_first, 2),
           "pair2_gbps": round(b1 / (p_med / 2e3) / 1e9, 2)}
    res["pair_faster_pct"] = round((g_med - p_med) / g_med * 100, 1)
    if rank in (0, 1, 4, 8, 9, 12):
        print("PAIRS_RESULT " + json.dumps(res), flush=True)
    dist.barrier(); dist.destroy_process_group()

if __name__ == "__main__":
    main()
