#!/usr/bin/env python3
"""NCCL counterpart of probe_mccl32.py -- same shapes, same measurements, CUDA/NCCL instead of MUSA/MCCL.

Launch with torchrun, exactly like the MUSA side:
    torchrun --nnodes 2 --node_rank R --nproc_per_node 8 --master_addr A --master_port P probe_nccl16.py

Per rank: init time, a 1 MiB bf16 allreduce (checked), and a 32 MiB send/recv ring between
same-index GPU pairs across the two nodes (rank r <-> r+8), median of 5 round trips.
Prints PROBE_RESULT as JSON on ranks 0 and 8, plus the NCCL transport lines from the log.

Why both launchers: on MUSA the same 8-processes-per-node shape worked under mpirun+mccl-test but
crashed under torchrun+torch.distributed. The NCCL side therefore has two entry points with
identical shapes -- this one (torchrun) and the nccl-tests binary (mpirun) -- so a difference, if
any, can be attributed to the launcher rather than to "many processes, one big group".
"""
import json
import os
import statistics
import time
from datetime import timedelta

import torch
import torch.distributed as dist


def main():
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    t0 = time.perf_counter()
    dist.init_process_group(backend="nccl", timeout=timedelta(seconds=240))
    t_init = time.perf_counter() - t0

    # allreduce check in fp32; re-initialise each round, otherwise the sums compound
    expected = float(sum(range(1, world + 1)))
    ok = True
    for _ in range(3):
        small = torch.ones(1 << 19, dtype=torch.float32, device="cuda") * (rank + 1)
        dist.all_reduce(small)
        torch.cuda.synchronize()
        ok = ok and bool(torch.all(small == expected).item())

    big = torch.randn(8192, 2048, dtype=torch.bfloat16, device="cuda")   # 32 MiB
    half = world // 2
    nxt, prv = (rank + half) % world, (rank - half) % world
    rtts = []
    for _ in range(5):
        dist.barrier(); torch.cuda.synchronize()
        t1 = time.perf_counter()
        ops = []
        if rank < half:
            ops.append(dist.isend(big, nxt)); ops.append(dist.irecv(big, nxt))
        else:
            ops.append(dist.irecv(big, prv)); ops.append(dist.isend(big, prv))
        for op in ops:
            op.wait()
        torch.cuda.synchronize()
        rtts.append((time.perf_counter() - t1) * 1e3)

    res = {"rank": rank, "init_s": round(t_init, 1), "allreduce_ok": ok,
           "p2p_rtt_ms": round(statistics.median(rtts), 2),
           "nccl": list(torch.cuda.nccl.version()), "torch": torch.__version__,
           "hca": os.environ.get("NCCL_IB_HCA"), "gid": os.environ.get("NCCL_IB_GID_INDEX")}
    if rank in (0, half):
        print("PROBE_RESULT " + json.dumps(res), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
