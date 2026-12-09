"""Per-GPU-pair MCCL RoCE groups: the way around the 8-ranks-per-node IB crash.

Why this shape: a single MCCL communicator holding 8 local ranks crashes at IB init on this stack
(`*** stack smashing detected ***`, reproduced 2026-12-09). The R74 report describes the shipped
PP transport as *eight independent two-rank MCCL groups*, one per cross-node GPU pair, with the
main training process never opening IB. This script tests exactly that shape in isolation:

  torchrun --nnodes 2 --nproc_per_node 8 ... test_roce_pairs.py

  - the default process group is gloo, so no 16-rank MCCL/IB communicator is ever created;
  - eight 2-rank MCCL groups are created, [i, i+8] for i in 0..7 (all ranks create all eight,
    because dist.new_group is a collective);
  - rank i and rank i+8 ping-pong 32 / 64 MiB BF16 tensors on their own group and every rank
    reports its own latency, so the slowest pair is visible (the report quotes the slowest rank's
    median).

Environment for RoCE (the runner sets it): /dev/infiniband mapped, MCCL_IB_HCA=<hca>:<port>,
MCCL_IB_GID_INDEX=3, MCCL_IB_ROCE_VERSION_NUM=2, MCCL_SOCKET_IFNAME=bond0 for bootstrap.
Evidence that the data path is IB: the MUSA_DEBUG=INFO log lines /res NET/IB .../GDRDMA, plus the
measured latency against the Socket baseline from test_p2p_unit.py.
"""
import json
import os
import statistics
import time
from datetime import timedelta

import torch
import torch_musa  # noqa: F401
import torch.distributed as dist

SIZES_MIB = [int(s) for s in os.environ.get("P2P_UNIT_SIZES", "32,64").split(",") if s]
ROUNDS = int(os.environ.get("P2P_UNIT_ROUNDS", "6"))
WARMUP = 2


def main():
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.musa.set_device(local)
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    stride = int(os.environ.get("QWEN_RANKS_PER_NODE", os.environ.get("NPROC_PER_NODE", "8")))
    # gloo carries the rendezvous and the group creation; MCCL only ever sees two ranks.
    dist.init_process_group(backend="gloo", timeout=timedelta(seconds=300))
    pairs = [(i, i + stride) for i in range(min(stride, world)) if i + stride < world]
    groups = [dist.new_group(list(p), backend="mccl") for p in pairs]
    my_index = rank % stride
    my_group = groups[my_index]
    my_pair = pairs[my_index]
    peer = my_pair[1] if rank == my_pair[0] else my_pair[0]

    out = {"rank": rank, "pair": list(my_pair), "peer": peer, "ranks_per_node": stride,
           "ib_hca": os.environ.get("MCCL_IB_HCA"), "gid": os.environ.get("MCCL_IB_GID_INDEX"),
           "sizes_mib": SIZES_MIB}
    dist.barrier()                      # gloo barrier is fine, MCCL has not run yet
    for mib in SIZES_MIB:
        n = mib * 1024 * 1024 // 2
        buf = torch.randn(n, dtype=torch.bfloat16, device="musa")
        try:
            for _ in range(WARMUP):
                _pingpong(my_group, buf, rank, peer)
            torch.musa.synchronize()
            times = []
            for _ in range(ROUNDS):
                torch.musa.synchronize()
                t0 = time.perf_counter()
                _pingpong(my_group, buf, rank, peer)
                torch.musa.synchronize()
                times.append((time.perf_counter() - t0) * 1e3)
            one_way = statistics.median(times) / 2
            out[f"{mib}MiB"] = {"median_ms": round(statistics.median(times), 3),
                                "min_ms": round(min(times), 3), "max_ms": round(max(times), 3),
                                "one_way_ms": round(one_way, 3),
                                "gbps": round(mib * 1024 * 1024 / (one_way / 1e3) / 1e9, 2)}
        except Exception as exc:  # noqa: BLE001
            out[f"{mib}MiB"] = {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}
    print("ROCE_PAIRS_RESULT " + json.dumps(out, sort_keys=True), flush=True)
    dist.barrier()
    dist.destroy_process_group()


def _pingpong(group, buf, rank, peer):
    if rank < peer:
        dist.send(buf, peer, group=group)
        dist.recv(buf, peer, group=group)
    else:
        dist.recv(buf, peer, group=group)
        dist.send(buf, peer, group=group)


if __name__ == "__main__":
    main()
