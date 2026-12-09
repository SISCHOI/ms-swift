"""Two-node test of the RoCE worker pair, without any training.

Each node runs this script on one GPU. It starts the worker half of qwen_roce_p2p.py, then runs a
sequence of exchanges that mimic the pipeline pattern: node0 sends a pattern and receives one back,
node1 sends the pattern+1 and receives node0's. After 20 rounds every received element must match the
expected value exactly, and the mean per-exchange time is reported.

    node0: QWEN_P2P_ROCE=1 RANK=0 LOCAL_RANK=0 NODE_RANK=0 MASTER_ADDR=<node0> python3 test_roce_worker.py
    node1: QWEN_P2P_ROCE=1 RANK=8 LOCAL_RANK=0 NODE_RANK=1 MASTER_ADDR=<node0> python3 test_roce_worker.py
"""
import os
import time

import torch
import torch_musa  # noqa: F401

import qwen_roce_p2p as transport

N_ELEMENTS = 8192 * 2048          # 32 MiB in bf16: one pipeline tensor for micro-batch 1
ROUNDS = 20


def main():
    node_rank = int(os.environ.get("NODE_RANK", "0"))
    os.environ["QWEN_P2P_ROCE_MASTER"] = os.environ["MASTER_ADDR"]
    transport.install()
    if transport._STATE["worker"] is None:
        print("ROCE_WORKER_TEST worker not started", flush=True)
        raise SystemExit(1)

    device = torch.device("musa:0")
    # Fill the send buffer via the module's own isend path so the test exercises the real seam.
    torch.musa.synchronize()
    times = []
    for round_index in range(ROUNDS):
        value = (node_rank + 1) * 1000 + round_index
        out = torch.full((N_ELEMENTS,), float(value), dtype=torch.bfloat16, device=device)
        got = torch.empty(N_ELEMENTS, dtype=torch.bfloat16, device=device)
        t0 = time.perf_counter()
        transport._roce_isend(out, 1 - node_rank).wait()
        transport._roce_irecv(got, 1 - node_rank).wait()
        torch.musa.synchronize()
        times.append(time.perf_counter() - t0)
        expected = float((1 - node_rank + 1) * 1000 + round_index)
        mismatch = int((got.float() != expected).sum().item())
        if mismatch:
            print(f"ROCE_WORKER_TEST round {round_index}: MISMATCH {mismatch} of {N_ELEMENTS} "
                  f"(expected {expected}, got {float(got[0])})", flush=True)
            break
    else:
        good = sorted(times[1:])
        mid = good[len(good) // 2]
        print(f"ROCE_WORKER_TEST OK {ROUNDS} rounds, median {mid * 1e3:.3f} ms, "
              f"min {good[0] * 1e3:.3f} ms, max {good[-1] * 1e3:.3f} ms per round-trip of "
              f"{2 * N_ELEMENTS * 2 / 2**20:.0f} MiB", flush=True)
    transport._STATE["pipe"].send(None)
    transport._STATE["worker"].join(timeout=60)


if __name__ == "__main__":
    main()
