"""Isolated cross-node point-to-point test: MCCL p2p, our TCP p2p, and MCCL collectives.

One script, three modes, chosen by P2P_UNIT_MODE. Every run is torchrun over two nodes, so the
numbers are the same network path the pipeline training uses.

  mccl_p2p   MCCL point-to-point, sizes from P2P_UNIT_SIZES (MiB). `send`/`recv` on a two-rank
             subgroup *and* on the global group, because Megatron's pipeline used the global
             communicator and the group size was one of the suspects. P2P_UNIT_PEER picks the
             peer (default: world_size // 2, i.e. a rank on the other node in a 2 x 8 run).
  tcp_p2p    the shipped transport: qwen_tcp_p2p.setup_tcp_mesh() then tcp_isend / tcp_irecv.wait,
             the exact pair of calls Megatron's p2p layer ends up making.
  mccl_coll  control: MCCL AllGather + ReduceScatter on a 4-rank group spanning both nodes with the
             real expert-parallel shapes (8,192 tokens per rank, hidden 2,048 bf16), i.e. 134 MB
             gathered. This is the traffic that was *kept* on MCCL.

Each configuration is wrapped in a bash `timeout` by run_p2p_unit.sh: a hang shows up as "no
P2P_UNIT_RESULT line" plus the exit code, which is itself the result (MCCL's cross-node socket
path did not fail loudly, it stalled).

    torchrun --nnodes 2 --node_rank R --nproc_per_node N ... test_p2p_unit.py
"""
import json
import os
import statistics
import time
from datetime import timedelta

import torch
import torch_musa  # noqa: F401
import torch.distributed as dist

MODE = os.environ.get("P2P_UNIT_MODE", "mccl_p2p")
SIZES_MIB = [int(s) for s in os.environ.get("P2P_UNIT_SIZES", "1,8,32").split(",") if s]
ROUNDS = int(os.environ.get("P2P_UNIT_ROUNDS", "8"))
WARMUP = 2
H, SEQ = 2048, 8192                      # one micro-batch of activations: [8192, 2048] bf16 = 32 MiB
RESULT = {"mode": MODE, "rank": int(os.environ["RANK"]), "world": int(os.environ["WORLD_SIZE"])}


def log(*parts):
    if RESULT["rank"] == 0:
        print(*parts, flush=True)


def stats(times):
    return {"median_ms": round(statistics.median(times), 2), "min_ms": round(min(times), 2),
            "max_ms": round(max(times), 2), "n": len(times)}


def make_groups(peer):
    """Every process group is created here, by ALL ranks: dist.new_group is a collective.

    Creating the two-rank test group only on ranks 0 and peer is what made the 16-rank runs die
    in MCCL's watchdog with "unhandled system error" -- the other fourteen ranks never joined the
    call. Two-rank runs hid it, because there every rank was a member."""
    world = dist.get_world_size()
    pair_ranks = sorted({0, peer})
    coll_ranks = sorted({0, 1, world // 2, world // 2 + 1}) if world >= 4 else list(range(world))
    return dist.new_group(pair_ranks), dist.new_group(coll_ranks)


def mccl_pingpong(group, buf, peer, rounds):
    """One-way latency: rank p sends, the peer receives and echoes, p waits. RTT split in half."""
    times = []
    for _ in range(rounds):
        dist.barrier(group=group)
        torch.musa.synchronize()
        t0 = time.perf_counter()
        if RESULT["rank"] == peer:
            dist.send(buf, 0, group=group)
            dist.recv(buf, 0, group=group)
        elif RESULT["rank"] == 0:
            dist.recv(buf, peer, group=group)
            dist.send(buf, peer, group=group)
        torch.musa.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    return times


def bench_mccl_p2p(pair):
    peer_env = os.environ.get("P2P_UNIT_PEER") or ""
    peer = int(peer_env) if peer_env else dist.get_world_size() // 2
    RESULT["peer"] = peer
    if RESULT["rank"] not in (0, peer):
        dist.barrier()
        return
    groups = {"world": dist.group.WORLD, "pair": pair}
    for mib in SIZES_MIB:
        n = mib * 1024 * 1024 // 2                       # bf16 elements
        buf = torch.randn(n, dtype=torch.bfloat16, device="musa")
        for name, group in groups.items():
            key = f"{name}_{mib}MiB"
            try:
                mccl_pingpong(group, buf, peer, WARMUP)
                times = mccl_pingpong(group, buf, peer, ROUNDS)
                one_way = statistics.median(times) / 2
                RESULT[key] = dict(stats(times), one_way_ms=round(one_way, 2),
                                   gbps=round(mib * 1024 * 1024 / (one_way / 1e3) / 1e9, 3))
            except Exception as exc:                      # noqa: BLE001
                RESULT[key] = {"error": f"{type(exc).__name__}: {str(exc)[:160]}"}
            log(f"  {name:6s} {mib:3d} MiB  {RESULT[key]}")
    dist.barrier()


def bench_tcp_p2p():
    import qwen_tcp_p2p as T

    peer_env = os.environ.get("P2P_UNIT_PEER") or ""
    peer = int(peer_env) if peer_env else dist.get_world_size() // 2
    RESULT["peer"] = peer
    if RESULT["rank"] not in (0, peer):
        dist.barrier()
        return
    T.setup_tcp_mesh()
    for mib in SIZES_MIB:
        n = mib * 1024 * 1024 // 2
        a = torch.randn(n, dtype=torch.bfloat16, device="musa")
        b = torch.empty_like(a)
        for _ in range(WARMUP):
            _tcp_pingpong(T, a, b, peer)
        times = []
        for _ in range(ROUNDS):
            dist.barrier(group=T._g._gloo_group())
            torch.musa.synchronize()
            t0 = time.perf_counter()
            _tcp_pingpong(T, a, b, peer)
            torch.musa.synchronize()
            times.append((time.perf_counter() - t0) * 1e3)
        one_way = statistics.median(times) / 2
        RESULT[f"tcp_{mib}MiB"] = dict(stats(times), one_way_ms=round(one_way, 2),
                                       gbps=round(mib * 1024 * 1024 / (one_way / 1e3) / 1e9, 3))
        log(f"  tcp    {mib:3d} MiB  {RESULT[f'tcp_{mib}MiB']}")
    dist.barrier()


def _tcp_pingpong(T, a, b, peer):
    """Same shape as Megatron's exchange: post a receive, then send, then wait on the receive."""
    if RESULT["rank"] == 0:
        req = T.tcp_irecv(b, peer)
        T.tcp_isend(a, peer)
        req.wait()
    else:
        req = T.tcp_irecv(b, 0)
        T.tcp_isend(a, 0)
        req.wait()


def bench_mccl_coll(group):
    """The traffic that stayed on MCCL: EP AllGather / ReduceScatter at the real shapes."""
    ranks = sorted(dist.get_process_group_ranks(group))
    RESULT["collective_ranks"] = ranks
    if RESULT["rank"] in ranks:
        per_rank = torch.randn(SEQ, H, dtype=torch.bfloat16, device="musa")
        gathered = torch.empty(len(ranks) * SEQ, H, dtype=torch.bfloat16, device="musa")
        chunk = torch.empty(SEQ, H, dtype=torch.bfloat16, device="musa")
        for label, fn in (("all_gather", lambda: dist.all_gather_into_tensor(gathered, per_rank, group=group)),
                          ("reduce_scatter", lambda: dist.reduce_scatter_tensor(chunk, gathered, group=group))):
            for _ in range(WARMUP):
                fn()
            torch.musa.synchronize()
            times = []
            for _ in range(4):
                dist.barrier(group=group)
                torch.musa.synchronize()
                t0 = time.perf_counter()
                fn()
                torch.musa.synchronize()
                times.append((time.perf_counter() - t0) * 1e3)
            mib = len(ranks) * SEQ * H * 2 / 1024 ** 2
            RESULT[label] = dict(stats(times), total_mib=round(mib, 1),
                                 gbps=round(mib * 1024 * 1024 / (statistics.median(times) * 1e3) / 1e9, 3))
            log(f"  {label} {len(ranks)} ranks {mib:.1f} MiB  {RESULT[label]}")
    dist.barrier()


def main():
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.musa.set_device(local)
    # device_id tells MCCL which accelerator this rank owns. Without it MCCL warns that the device
    # is "currently unknown", guesses GPU 0, and with more than one rank per node the init
    # ALLREDUCE dies (C3/C4/C5) -- the same code path training exercises successfully.
    dist.init_process_group(backend="mccl", timeout=timedelta(seconds=300),
                            device_id=torch.device("musa", local))
    RESULT["mccl"] = {"ib_hca": os.environ.get("MCCL_IB_HCA"), "ib_disable": os.environ.get("MCCL_IB_DISABLE"),
                      "socket_ifname": os.environ.get("MCCL_SOCKET_IFNAME")}
    dist.barrier()
    peer_env = os.environ.get("P2P_UNIT_PEER") or ""
    peer = int(peer_env) if peer_env else dist.get_world_size() // 2
    pair, coll = make_groups(peer)
    if MODE == "mccl_p2p":
        bench_mccl_p2p(pair)
    elif MODE == "tcp_p2p":
        bench_tcp_p2p()
    elif MODE == "mccl_coll":
        bench_mccl_coll(coll)
    else:
        raise SystemExit(f"unknown P2P_UNIT_MODE {MODE}")
    if RESULT["rank"] == 0:
        print("P2P_UNIT_RESULT " + json.dumps(RESULT, sort_keys=True), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
