"""Can one process hold a Socket 16-rank MCCL group AND eight RoCE two-rank groups?

MCCL is NCCL-like, so it reads its transport environment when a communicator is created. If that
holds on this build, the RoCE-pairs PP transport needs no worker subprocess and no device IPC at
all: set MCCL_IB_DISABLE=1 for the 16-rank init (EP/DP collectives stay on Socket, which is what
they use today), then drop it and create the eight two-rank groups with IB enabled.

Run with /dev/infiniband mapped and MCCL_IB_HCA / MCCL_IB_GID_INDEX / MCCL_IB_ROCE_VERSION_NUM set:
  torchrun --nnodes 2 --nproc_per_node 8 ... test_roce_pairs_inproc.py
Evidence the flip worked: the two-rank exchange latency (~1-2 ms for 32 MiB, vs 18-26 ms on
Socket) and the NET/IB lines in the MCCL_DEBUG log for the pair communicators only.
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
    saved = os.environ.get("MCCL_IB_DISABLE")
    os.environ["MCCL_IB_DISABLE"] = "1"          # 16-rank group: Socket, as in training today
    dist.init_process_group(backend="mccl", timeout=timedelta(seconds=300))
    out = {"rank": rank, "world": world, "stride": stride,
           "ib_hca": os.environ.get("MCCL_IB_HCA"), "gid": os.environ.get("MCCL_IB_GID_INDEX"),
           "roce_ver": os.environ.get("MCCL_IB_ROCE_VERSION_NUM")}

    # Control: the 16-rank group must still work (this is what EP/DP collectives ride on).
    t = torch.ones(1024, device="musa")
    try:
        dist.all_reduce(t)
        out["world_allreduce"] = "ok" if float(t[0].item()) == float(world) else f"wrong {float(t[0].item())}"
    except Exception as exc:  # noqa: BLE001
        out["world_allreduce"] = f"{type(exc).__name__}: {str(exc)[:120]}"

    # Flip IB on for the groups created from here on.
    if saved is None:
        os.environ.pop("MCCL_IB_DISABLE", None)
    else:
        os.environ["MCCL_IB_DISABLE"] = saved
    pairs = [(i, i + stride) for i in range(min(stride, world)) if i + stride < world]
    groups = [dist.new_group(list(p), backend="mccl") for p in pairs]
    idx = rank % stride
    group, pair = groups[idx], pairs[idx]
    peer = pair[1] if rank == pair[0] else pair[0]
    out["pair"] = list(pair)
    out["peer"] = peer
    for mib in SIZES_MIB:
        n = mib * 1024 * 1024 // 2
        buf = torch.randn(n, dtype=torch.bfloat16, device="musa")
        try:
            for _ in range(WARMUP):
                _pingpong(group, buf, rank, peer)
            torch.musa.synchronize()
            times = []
            for _ in range(ROUNDS):
                torch.musa.synchronize()
                t0 = time.perf_counter()
                _pingpong(group, buf, rank, peer)
                torch.musa.synchronize()
                times.append((time.perf_counter() - t0) * 1e3)
            one_way = statistics.median(times) / 2
            out[f"{mib}MiB"] = {"median_ms": round(statistics.median(times), 3),
                                "one_way_ms": round(one_way, 3),
                                "gbps": round(mib * 1024 * 1024 / (one_way / 1e3) / 1e9, 2)}
        except Exception as exc:  # noqa: BLE001
            out[f"{mib}MiB"] = {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}
    print("ROCE_INPROC_RESULT " + json.dumps(out, sort_keys=True), flush=True)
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
