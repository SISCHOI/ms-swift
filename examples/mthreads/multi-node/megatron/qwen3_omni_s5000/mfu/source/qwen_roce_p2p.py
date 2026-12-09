"""MCCL RoCE pipeline transport, worked out as a pair of worker processes.

Why a second process: MCCL reads its transport environment once, at the first init_process_group of a
process (verified here on 2026-12-09: groups created after clearing MCCL_IB_DISABLE still came up
NET/Socket). The training process must therefore keep its EP/DP collectives on the Socket path, and
the cross-node pipeline tensors move through a separate process that opens IB from the start.

Shape of the design, matching what the R74 report describes:
  * one worker process per local GPU, paired with the same-rank worker on the other node, using a
    two-rank MCCL RoCE group (measured here: 1.12-2.33 ms one way for 32 MiB, i.e. NET/IB/GDRDMA);
  * the training process and its worker share two device buffers through spawn (verified: a spawn
    child gets the same device pointer and its writes are visible to the parent);
  * the training process copies a tensor into the send buffer, tells the worker over a pipe, and the
    worker posts isend+irecv of the pair in one exchange so both directions travel together.

This module is the training-process half. It replaces the staged isend/irecv used by the TCP transport
through the same seam, and falls back to whatever was installed before if anything does not match.

    QWEN_P2P_ROCE=1 (launcher knob P2P_ROCE=1) plus QWEN_P2P_ROCE_MASTER (node0 address) and
    QWEN_P2P_ROCE_PORT (base port; worker for local rank i uses port + i).
"""
import multiprocessing as mp
import os
import time

import torch

_STATE = {
    "installed": False,
    "worker": None,
    "pipe": None,
    "send_buf": None,
    "recv_buf": None,
    "pending_send": None,
    "pending_recv": None,
    "exchanges": 0,
    "bytes": 0,
    "fallback_send": None,
    "fallback_recv": None,
    "local_rank": None,
    "node_rank": None,
}


def _enabled():
    return os.environ.get("QWEN_P2P_ROCE", "0") == "1"


def _log(message):
    print(f"QWEN_P2P_ROCE rank {os.environ.get('RANK', '?')}: {message}", flush=True)


class _Request:
    def __init__(self, wait_fn, what):
        self._wait_fn = wait_fn
        self.what = what

    def wait(self):
        return self._wait_fn()


def _worker_main(device, node_rank, peer_addr, port, send_buf, recv_buf, pipe):
    """Runs in the spawned child: joins the two-rank RoCE group and services exchanges."""
    os.environ.setdefault("MASTER_ADDR", peer_addr)
    os.environ.setdefault("MASTER_PORT", str(port))
    os.environ["MCCL_IB_GID_INDEX"] = os.environ.get("MCCL_IB_GID_INDEX", "3")
    os.environ["MCCL_IB_ROCE_VERSION_NUM"] = os.environ.get("MCCL_IB_ROCE_VERSION_NUM", "2")
    os.environ.setdefault("MCCL_SOCKET_IFNAME", "bond0")
    # IB must be enabled in this process from its very first init, so clear any inherited disable flag.
    os.environ.pop("MCCL_IB_DISABLE", None)
    os.environ["MCCL_IB_DISABLE"] = "0"

    import torch.distributed as dist

    torch.musa.set_device(device)
    dist.init_process_group(backend="mccl", init_method=f"tcp://{peer_addr}:{port}",
                            world_size=2, rank=node_rank)
    rank = dist.get_rank()
    peer = 1 - rank
    torch.musa.synchronize()
    pipe.send(("ready", rank))

    while True:
        try:
            command = pipe.recv()
        except EOFError:
            break
        if command is None or command[0] == "stop":
            break
        if command[0] == "exchange":
            nbytes = command[1]
            n_send, n_recv = command[2], command[3]
            send_view = send_buf[:n_send].view(torch.uint8).reshape(-1) if n_send else None
            recv_view = recv_buf[:n_recv].view(torch.uint8).reshape(-1) if n_recv else None
            work_send = dist.isend(send_view, peer) if n_send else None
            work_recv = dist.irecv(recv_view, peer) if n_recv else None
            if work_send is not None:
                work_send.wait()
            if work_recv is not None:
                work_recv.wait()
            torch.musa.synchronize()
            pipe.send(("done", nbytes))
    try:
        dist.destroy_process_group()
    except Exception:  # noqa: BLE001
        pass


def _start_worker():
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    per_node = int(os.environ.get("LOCAL_WORLD_SIZE", os.environ.get("NPROC_PER_NODE", "8")))
    node_rank = int(os.environ.get("RANK", "0")) // max(per_node, 1)
    master = os.environ.get("QWEN_P2P_ROCE_MASTER") or os.environ.get("MASTER_ADDR")
    port = int(os.environ.get("QWEN_P2P_ROCE_PORT", "31000")) + local_rank
    if not master:
        raise RuntimeError("no master address for the RoCE worker")

    # Room for one pipeline tensor in each direction; 8192 tokens x 1 sequence x 2048 bf16 = 32 MiB.
    elements = int(os.environ.get("QWEN_P2P_ROCE_ELEMENTS", str(8192 * 4 * 2048)))
    device = torch.device(f"musa:{local_rank}")
    send_buf = torch.empty(elements, dtype=torch.bfloat16, device=device)
    recv_buf = torch.empty(elements, dtype=torch.bfloat16, device=device)

    ctx = mp.get_context("spawn")
    parent_pipe, child_pipe = ctx.Pipe()
    worker = ctx.Process(target=_worker_main,
                         args=(local_rank, node_rank, master, port, send_buf, recv_buf, child_pipe),
                         daemon=True)
    worker.start()
    kind, payload = parent_pipe.recv() if parent_pipe.poll(240) else (None, None)
    if kind != "ready":
        raise RuntimeError(f"RoCE worker did not become ready (got {kind})")
    _STATE.update({"worker": worker, "pipe": parent_pipe, "send_buf": send_buf, "recv_buf": recv_buf,
                   "local_rank": local_rank, "node_rank": node_rank})
    _log(f"worker ready: local_rank {local_rank}, node_rank {node_rank}, master {master}:{port}, "
         f"buffers {send_buf.numel() * 2 / 2**20:.0f} MiB each")
    return True


def _run_exchange(nbytes):
    """Hand the current pair of buffers to the worker and wait for it."""
    send = _STATE["pending_send"]
    recv = _STATE["pending_recv"]
    if send is None or recv is None:
        return
    # The copy into the send buffer has to be complete on the device before the worker is told to
    # send it, otherwise the peer can read a half-written buffer.
    torch.musa.current_stream().synchronize()
    _STATE["pipe"].send(("exchange", int(nbytes), int(send.numel()), int(recv.numel())))
    while True:
        kind, value = _STATE["pipe"].recv()
        if kind == "done":
            break
    _STATE["exchanges"] += 1
    _STATE["bytes"] += int(nbytes)
    torch.musa.current_stream().synchronize()


def _roce_isend(tensor, dst, stream="fwd"):
    send_buf = _STATE["send_buf"]
    if send_buf is None or tensor.numel() > send_buf.numel():
        if _STATE["fallback_send"] is not None:
            return _STATE["fallback_send"](tensor, dst, stream)
        raise RuntimeError("RoCE send buffer too small and no fallback")

    def wait():
        send_buf[:tensor.numel()].view_as(tensor).copy_(tensor)
        _STATE["pending_send"] = send_buf[:tensor.numel()].view_as(tensor)
        _maybe_exchange()

    return _Request(wait, f"roce isend {tuple(tensor.shape)} -> rank {dst}")


def _roce_irecv(tensor, src, stream="fwd"):
    recv_buf = _STATE["recv_buf"]
    if recv_buf is None or tensor.numel() > recv_buf.numel():
        if _STATE["fallback_recv"] is not None:
            return _STATE["fallback_recv"](tensor, src, stream)
        raise RuntimeError("RoCE recv buffer too small and no fallback")

    pending = {}

    def wait():
        _STATE["pending_recv"] = recv_buf[:tensor.numel()].view_as(tensor)
        _maybe_exchange()
        tensor.copy_(_STATE["pending_recv"])
        _STATE["pending_recv"] = None

    return _Request(wait, f"roce irecv {tuple(tensor.shape)} <- rank {src}")


def _maybe_exchange():
    send = _STATE["pending_send"]
    recv = _STATE["pending_recv"]
    if send is None or recv is None:
        return
    nbytes = max(send.numel(), recv.numel()) * send.element_size()
    _run_exchange(nbytes)
    _STATE["pending_send"] = None


def install():
    if not _enabled() or _STATE["installed"]:
        return
    _STATE["installed"] = True
    try:
        from qwen_tcp_p2p import tcp_isend, tcp_irecv
        _STATE["fallback_send"] = tcp_isend
        _STATE["fallback_recv"] = tcp_irecv
    except Exception:  # noqa: BLE001
        pass
    try:
        _start_worker()
    except Exception as exc:  # noqa: BLE001
        _log(f"worker start failed, keeping the previous transport: {type(exc).__name__}: {str(exc)[:200]}")
        return
    try:
        from swift.megatron import gloo_p2p_compat as _  # noqa: F401
    except Exception:  # noqa: BLE001
        pass
    import megatron.core.pipeline_parallel.p2p_communication as p2p
    _g = None
    try:
        import swift.megatron.global_vars as _gv
        _g = _gv.get_global_variables()
    except Exception:  # noqa: BLE001
        pass
    if _g is not None and hasattr(_g, "_staged_isend"):
        _g._staged_isend = _roce_isend
        _g._staged_irecv = _roce_irecv
        _log("staged isend/irecv replaced with the RoCE worker path")
    else:
        _log("could not find the staged isend/irecv hooks; RoCE path not armed")
