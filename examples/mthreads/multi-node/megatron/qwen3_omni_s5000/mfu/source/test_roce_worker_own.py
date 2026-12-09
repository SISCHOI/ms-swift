"""Separate the two factors behind the RoCE worker failure.

The previous test had a spawned child that (a) held device tensors shared from the parent and (b)
initialised MCCL. It died at the first synchronise after init_process_group. This test keeps (b) and
drops (a): the worker allocates its own device buffers, so the only thing under test is "spawned child
process + two-rank MCCL RoCE group".

    node0: QWEN_P2P_ROCE=1 RANK=0 LOCAL_RANK=0 NODE_RANK=0 MASTER_ADDR=<node0> python3 test_roce_worker_own.py
    node1: QWEN_P2P_ROCE=1 RANK=8 LOCAL_RANK=0 NODE_RANK=1 MASTER_ADDR=<node0> python3 test_roce_worker_own.py
"""
import multiprocessing as mp
import os
import time

import torch
import torch_musa  # noqa: F401

N_ELEMENTS = 8192 * 2048
ROUNDS = 20


def _worker_main(device, node_rank, master, port, pipe):
    os.environ.setdefault("MASTER_ADDR", master)
    os.environ["MCCL_IB_GID_INDEX"] = os.environ.get("MCCL_IB_GID_INDEX", "3")
    os.environ["MCCL_IB_ROCE_VERSION_NUM"] = os.environ.get("MCCL_IB_ROCE_VERSION_NUM", "2")
    os.environ.setdefault("MCCL_SOCKET_IFNAME", "bond0")
    os.environ["MCCL_IB_DISABLE"] = "0"
    import torch.distributed as dist

    torch.musa.set_device(device)
    pipe.send(("stage", "before_init"))
    dist.init_process_group(backend="mccl", init_method=f"tcp://{master}:{port}",
                            world_size=2, rank=node_rank)
    pipe.send(("stage", "after_init_before_sync"))
    torch.musa.synchronize()
    pipe.send(("stage", "after_sync"))
    peer = 1 - dist.get_rank()

    send_buf = torch.empty(N_ELEMENTS, dtype=torch.bfloat16, device=device)
    recv_buf = torch.empty(N_ELEMENTS, dtype=torch.bfloat16, device=device)
    pipe.send(("stage", "buffers_allocated"))

    times = []
    for round_index in range(ROUNDS):
        value = float((node_rank + 1) * 1000 + round_index)
        send_buf.fill_(value)
        torch.musa.synchronize()
        t0 = time.perf_counter()
        work_send = dist.isend(send_buf, peer)
        work_recv = dist.irecv(recv_buf, peer)
        work_send.wait()
        work_recv.wait()
        torch.musa.synchronize()
        times.append(time.perf_counter() - t0)
        expected = float((1 - node_rank + 1) * 1000 + round_index)
        mismatch = int((recv_buf.float() != expected).sum().item())
        if mismatch:
            pipe.send(("result", {"mismatch": mismatch, "round": round_index, "expected": expected,
                                  "got": float(recv_buf[0])}))
            return
    good = sorted(times[1:])
    pipe.send(("result", {"mismatch": 0, "median_ms": good[len(good) // 2] * 1e3,
                          "min_ms": good[0] * 1e3, "max_ms": good[-1] * 1e3}))
    try:
        dist.destroy_process_group()
    except Exception:  # noqa: BLE001
        pass


def main():
    node_rank = int(os.environ.get("NODE_RANK", "0"))
    master = os.environ["MASTER_ADDR"]
    port = int(os.environ.get("QWEN_P2P_ROCE_PORT", "31100"))
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    worker = ctx.Process(target=_worker_main, args=(0, node_rank, master, port, child), daemon=True)
    worker.start()
    stages = []
    result = None
    deadline = time.time() + 300
    while time.time() < deadline:
        if not parent.poll(1.0):
            if not worker.is_alive():
                break
            continue
        try:
            kind, payload = parent.recv()
        except EOFError:
            break
        if kind == "stage":
            stages.append(payload)
            print(f"ROCE_OWN node{node_rank}: {payload}", flush=True)
        elif kind == "result":
            result = payload
            break
    print(f"ROCE_OWN node{node_rank}: stages={stages} result={result} alive={worker.is_alive()}",
          flush=True)
    worker.join(timeout=30)
    print(f"ROCE_OWN node{node_rank}: exitcode={worker.exitcode}", flush=True)


if __name__ == "__main__":
    main()
