"""RoCE exchange from a child started with subprocess.Popen instead of mp.spawn.

The spawn-based child fails at its first MCCL isend/irecv with MUSA "unknown error" even when it
allocates its own buffers, so the question is whether the failure is specific to how the process is
created. torchrun-launched processes handled the same two-rank RoCE group fine earlier in the session.

Child protocol: args --node/--master/--port; prints stage lines to stdout, then a RESULT line.

    python3 test_roce_popen.py            # parent role on each node
"""
import os
import subprocess
import sys
import time

N_ELEMENTS = 8192 * 2048
ROUNDS = 20
CHILD = os.path.abspath(__file__)


def child_main():
    node_rank = int(sys.argv[sys.argv.index("--node") + 1])
    master = sys.argv[sys.argv.index("--master") + 1]
    port = int(sys.argv[sys.argv.index("--port") + 1])

    import torch
    import torch_musa  # noqa: F401
    import torch.distributed as dist

    os.environ["MCCL_IB_GID_INDEX"] = os.environ.get("MCCL_IB_GID_INDEX", "3")
    os.environ["MCCL_IB_ROCE_VERSION_NUM"] = os.environ.get("MCCL_IB_ROCE_VERSION_NUM", "2")
    os.environ.setdefault("MCCL_SOCKET_IFNAME", "bond0")
    torch.musa.set_device(0)
    print(f"CHILD node{node_rank}: before_init", flush=True)
    # Replicating the configuration verified on 12/09: gloo carries the default group, MCCL is a
    # two-rank side group created with new_group(backend="mccl").
    from datetime import timedelta
    dist.init_process_group(backend="gloo", init_method=f"tcp://{master}:{port}",
                            world_size=2, rank=node_rank, timeout=timedelta(minutes=10))
    print(f"CHILD node{node_rank}: after_gloo_init", flush=True)
    pair = dist.new_group(ranks=[0, 1], backend="mccl", timeout=timedelta(minutes=10))
    print(f"CHILD node{node_rank}: after_mccl_new_group", flush=True)
    torch.musa.synchronize()
    print(f"CHILD node{node_rank}: after_sync", flush=True)
    peer = 1 - node_rank
    send_buf = torch.empty(N_ELEMENTS, dtype=torch.bfloat16, device="musa:0")
    recv_buf = torch.empty(N_ELEMENTS, dtype=torch.bfloat16, device="musa:0")
    print(f"CHILD node{node_rank}: buffers_allocated", flush=True)

    times = []
    for round_index in range(ROUNDS):
        send_buf.fill_(float((node_rank + 1) * 1000 + round_index))
        torch.musa.synchronize()
        t0 = time.perf_counter()
        ws = dist.isend(send_buf, peer, group=pair)
        wr = dist.irecv(recv_buf, peer, group=pair)
        ws.wait()
        wr.wait()
        torch.musa.synchronize()
        times.append(time.perf_counter() - t0)
        expected = float((1 - node_rank + 1) * 1000 + round_index)
        if int((recv_buf.float() != expected).sum().item()):
            print(f"CHILD node{node_rank}: MISMATCH round {round_index} expected {expected} "
                  f"got {float(recv_buf[0])}", flush=True)
            return
    good = sorted(times[1:])
    print(f"CHILD node{node_rank}: RESULT OK median {good[len(good) // 2] * 1e3:.3f} ms "
          f"min {good[0] * 1e3:.3f} max {good[-1] * 1e3:.3f}", flush=True)


def parent_main():
    node_rank = int(os.environ.get("NODE_RANK", "0"))
    master = os.environ["MASTER_ADDR"]
    port = int(os.environ.get("QWEN_P2P_ROCE_PORT", "31200"))
    child = subprocess.Popen(
        [sys.executable, CHILD, "--node", str(node_rank), "--master", master, "--port", str(port)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    last = []
    deadline = time.time() + 300
    while time.time() < deadline:
        line = child.stdout.readline()
        if not line:
            break
        line = line.rstrip()
        print(f"PARENT node{node_rank}: {line}", flush=True)
        last.append(line)
        if "RESULT" in line or "MISMATCH" in line:
            break
    child.wait(timeout=60)
    print(f"PARENT node{node_rank}: exitcode={child.returncode}", flush=True)


if __name__ == "__main__":
    if "--node" in sys.argv:
        child_main()
    else:
        parent_main()
