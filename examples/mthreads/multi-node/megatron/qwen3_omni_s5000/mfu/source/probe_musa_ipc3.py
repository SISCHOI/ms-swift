"""Second IPC route: torch's own tensor sharing, child started with spawn.

The raw musaIpc* API of this driver rejects opens (musaErrorInvalidValue even for a self-open with
the documented 64-byte handle and flag 0x01), but tensor.share_memory_() does not raise on a MUSA
tensor. If a spawned child receives the tensor and sees the same device memory, a RoCE worker
process can be built in Python with no ctypes at all.

  python3 probe_musa_ipc3.py            # parent, spawns the child
  python3 probe_musa_ipc3.py child      # child role
"""
import multiprocessing as mp
import os
import sys

import torch
import torch_musa  # noqa: F401


def parent():
    torch.musa.set_device(0)
    ctx = mp.get_context("spawn")
    t = torch.full((4096,), -1.0, dtype=torch.float32, device="musa:0")
    try:
        t.share_memory_()
        print("parent: share_memory_ ok")
    except Exception as exc:  # noqa: BLE001
        print("parent: share_memory_ failed:", repr(exc)[:160])
    torch.musa.synchronize()
    p = ctx.Process(target=child_main, args=(t,))
    p.start()
    p.join(300)
    print("parent: child exitcode", p.exitcode)
    torch.musa.synchronize()
    print("parent: after child", float(t[0].item()), float(t[-1].item()))


def child_main(t):
    try:
        torch.musa.set_device(0)
        print("child: got tensor on", t.device, "ptr", hex(t.data_ptr()), "is_musa", t.is_musa if hasattr(t, "is_musa") else "?")
        t.fill_(3.25)
        torch.musa.synchronize()
        print("child: wrote 3.25 into the shared tensor")
    except Exception as exc:  # noqa: BLE001
        print("child: failed:", repr(exc)[:240])


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "child":
        print("use the parent role; the child is spawned with the tensor argument")
    else:
        parent()
