"""Measure cross-node point-to-point inside the real training process, once, after step 1.

Why inside the run: an isolated container could not initialise MCCL at the rank counts training
uses (>=2 ranks per node died in MCCL's init ALLREDUCE while the training run itself is fine), so
the only place where both candidates can be measured on equal terms is the training process.

What it measures, on every rank, at the end of the first step (all ranks synchronised there):
  mccl   a two-rank MCCL group per pipeline pair (r, r+stride), the same send/recv shape Megatron's
         pipeline would use, ping-pong so both directions are exercised;
  tcp    the shipped transport (qwen_tcp_p2p.tcp_isend / tcp_irecv) between the same peers.

Sizes default to 8 and 32 MiB (32 MiB = one micro-batch of [8192, 2048] bf16 activations).
Every rank prints one line; rank 0 prints the aggregate. Then the hook disables itself.

    QWEN_P2P_UNIT=1 in the training environment (launcher knob P2P_UNIT=1).
"""
import json
import os
import statistics
import time

import torch

_SIZES = [int(s) for s in os.environ.get("QWEN_P2P_UNIT_SIZES", "8,32").split(",") if s]
_ROUNDS = int(os.environ.get("QWEN_P2P_UNIT_ROUNDS", "5"))
_DONE = {"ran": False}


def _stats(times):
    return {"median_ms": round(statistics.median(times), 2), "min_ms": round(min(times), 2),
            "max_ms": round(max(times), 2), "n": len(times)}


def _peer_pairs(world, stride):
    return [(i, i + stride) for i in range(min(stride, world)) if i + stride < world]


def _run():
    import torch.distributed as dist

    rank, world = dist.get_rank(), dist.get_world_size()
    stride = int(os.environ.get("QWEN_RANKS_PER_NODE", os.environ.get("NPROC_PER_NODE", "8")))
    pairs = _peer_pairs(world, stride)
    if not pairs:
        if rank == 0:
            print("QWEN_P2P_UNIT skipped: no cross-node pipeline pairs in this topology", flush=True)
        return
    # Every rank creates every pair group, in the same order: dist.new_group is a collective.
    groups = [dist.new_group(list(p)) for p in pairs]
    mine = groups[rank % stride] if rank % stride < len(groups) else groups[0]
    peer = rank + stride if rank + stride < world else rank - stride
    out = {"rank": rank, "peer": peer, "sizes_mib": _SIZES,
           "ranks_per_node": stride, "world": world}

    # --- MCCL p2p on the pair group
    for mib in _SIZES:
        n = mib * 1024 * 1024 // 2
        buf = torch.randn(n, dtype=torch.bfloat16, device="musa")
        try:
            for _ in range(2):                       # warm up connections
                _mccl_pingpong(dist, mine, buf, rank, peer)
            times = []
            for _ in range(_ROUNDS):
                torch.musa.synchronize()
                t0 = time.perf_counter()
                _mccl_pingpong(dist, mine, buf, rank, peer)
                torch.musa.synchronize()
                times.append((time.perf_counter() - t0) * 1e3)
            one_way = statistics.median(times) / 2
            out[f"mccl_{mib}MiB"] = dict(_stats(times), one_way_ms=round(one_way, 2),
                                        gbps=round(mib * 1024 * 1024 / (one_way / 1e3) / 1e9, 2))
        except Exception as exc:  # noqa: BLE001
            out[f"mccl_{mib}MiB"] = {"error": f"{type(exc).__name__}: {str(exc)[:150]}"}

    # --- our TCP transport between the same peers
    try:
        import qwen_tcp_p2p as T
        T.setup_tcp_mesh()
        for mib in _SIZES:
            n = mib * 1024 * 1024 // 2
            a = torch.randn(n, dtype=torch.bfloat16, device="musa")
            b = torch.empty_like(a)
            for _ in range(2):
                _tcp_pingpong(T, a, b, rank, peer)
            times = []
            for _ in range(_ROUNDS):
                torch.musa.synchronize()
                t0 = time.perf_counter()
                _tcp_pingpong(T, a, b, rank, peer)
                torch.musa.synchronize()
                times.append((time.perf_counter() - t0) * 1e3)
            one_way = statistics.median(times) / 2
            out[f"tcp_{mib}MiB"] = dict(_stats(times), one_way_ms=round(one_way, 2),
                                       gbps=round(mib * 1024 * 1024 / (one_way / 1e3) / 1e9, 2))
    except Exception as exc:  # noqa: BLE001
        out["tcp"] = {"error": f"{type(exc).__name__}: {str(exc)[:150]}"}

    print("QWEN_P2P_UNIT " + json.dumps(out, sort_keys=True), flush=True)
    dist.barrier()


def _mccl_pingpong(dist, group, buf, rank, peer):
    """rank sends then receives; the peer receives then sends. Both are inside the same group."""
    if rank < peer:
        dist.send(buf, peer, group=group)
        dist.recv(buf, peer, group=group)
    else:
        dist.recv(buf, peer, group=group)
        dist.send(buf, peer, group=group)


def _tcp_pingpong(T, a, b, rank, peer):
    req = T.tcp_irecv(b, peer)
    T.tcp_isend(a, peer)
    req.wait()


def install():
    """Wrap the metrics callback so the measurement runs once, at the end of step 1."""
    try:
        import s5000_megatron_callback as cb
    except ModuleNotFoundError:
        print("QWEN_P2P_UNIT: metrics callback not importable; run the measurement directly", flush=True)
        return
    original = cb.S5000MegatronCallback.on_step_end

    def on_step_end(self, *args, **kwargs):
        result = original(self, *args, **kwargs) if original else None
        if not _DONE["ran"]:
            _DONE["ran"] = True
            try:
                _run()
            except Exception as exc:  # noqa: BLE001
                print(f"QWEN_P2P_UNIT failed: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
        return result

    cb.S5000MegatronCallback.on_step_end = on_step_end
    print("QWEN_P2P_UNIT armed: MCCL vs TCP point-to-point measured at the end of step 1", flush=True)
