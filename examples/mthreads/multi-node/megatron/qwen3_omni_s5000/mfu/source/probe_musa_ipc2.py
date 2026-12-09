"""Can a child process open the parent's MUSA device allocation (musaIpc*), so a RoCE worker can
write straight into the training process's buffers?

This is the gating unknown for the worker-subprocess transport: the training process must keep its
own MCCL on Socket (MCCL reads its transport environment once per process, verified 2026-12-09:
groups created after an env flip still came up NET/Socket), while a per-GPU worker process opens
IB and moves data between the two nodes. For that the worker has to touch the training process's
device memory.

  python3 probe_musa_ipc2.py            # parent role, spawns its own child
  python3 probe_musa_ipc2.py child ...  # child role, used by the parent above

libmusart.so exports musaIpcGetMemHandle / musaIpcOpenMemHandle on this image; this probe checks
the sizes, the return codes and a device-to-device copy into the opened buffer.
"""
import ctypes
import os
import subprocess
import sys

import torch
import torch_musa  # noqa: F401

HANDLE_BYTES = 64
MUSA_MEMCPY_DEVICE_TO_DEVICE = 3


def _lib():
    lib = ctypes.CDLL("libmusart.so")
    lib.musaIpcGetMemHandle.argtypes = [ctypes.c_char_p, ctypes.c_void_p]
    lib.musaIpcGetMemHandle.restype = ctypes.c_int
    lib.musaIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_uint]
    lib.musaIpcOpenMemHandle.restype = ctypes.c_int
    lib.musaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    lib.musaMemcpy.restype = ctypes.c_int
    return lib


def parent():
    torch.musa.set_device(0)
    lib = _lib()
    n = 4096
    tensor = torch.full((n,), -1.0, dtype=torch.float32, device="musa:0")
    torch.musa.synchronize()
    handle = ctypes.create_string_buffer(HANDLE_BYTES)
    rc = lib.musaIpcGetMemHandle(handle, ctypes.c_void_p(tensor.data_ptr()))
    print(f"parent: musaIpcGetMemHandle rc={rc} dev_ptr=0x{tensor.data_ptr():x} bytes={n * 4}")
    if rc != 0:
        raise SystemExit(1)
    # self-open first: does this process accept its own handle, and with which flags?
    for flags in (0, 1, 2):
        p = ctypes.c_void_p()
        rc_self = lib.musaIpcOpenMemHandle(ctypes.byref(p), handle, flags)
        print(f"parent: self-open flags={flags} rc={rc_self} ptr={p.value} "
              f"{'MATCHES' if p.value == tensor.data_ptr() else ''}")
    out = subprocess.run([sys.executable, os.path.abspath(__file__), "child",
                          handle.raw.hex(), str(n * 4)], capture_output=True, text=True, timeout=240)
    print(out.stdout.strip()[-1200:])
    if out.returncode != 0:
        print(out.stderr.strip()[-800:])
    torch.musa.synchronize()
    print("parent after child:", float(tensor[0].item()), float(tensor[-1].item()))


def child(handle_hex, nbytes):
    torch.musa.set_device(0)
    lib = _lib()
    handle = bytes.fromhex(handle_hex)
    ptr = ctypes.c_void_p()
    for flags in (0, 1, 2):
        ptr = ctypes.c_void_p()
        rc_try = lib.musaIpcOpenMemHandle(ctypes.byref(ptr), handle, flags)
        print(f"child: open flags={flags} rc={rc_try} ptr={ptr.value}")
        if rc_try == 0:
            rc = 0
            break
    else:
        rc = 1
    print(f"child: musaIpcOpenMemHandle rc={rc} opened_ptr={ptr.value}")
    if rc != 0:
        raise SystemExit(1)
    n = int(nbytes) // 4
    src = torch.full((n,), 3.25, dtype=torch.float32, device="musa:0")
    torch.musa.synchronize()
    rc2 = lib.musaMemcpy(ptr, ctypes.c_void_p(src.data_ptr()), int(nbytes), MUSA_MEMCPY_DEVICE_TO_DEVICE)
    print(f"child: musaMemcpy(device->device into parent buffer) rc={rc2}")
    torch.musa.synchronize()
    if rc2 != 0:
        raise SystemExit(1)


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "child":
        child(sys.argv[2], sys.argv[3])
    else:
        parent()
