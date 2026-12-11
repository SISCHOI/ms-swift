#!/usr/bin/env python3
"""Drive the NV reference torchrun test on both H200s (they DO have passwordless ssh between them).
node1 (232) is launched detached first, node0 (231) runs in the foreground and waits at rendezvous."""
import os, subprocess, sys, time

PY = os.path.join(os.environ["LOCALAPPDATA"], r"Microsoft\WindowsApps\python3.13.exe")
SSHX = r"20261201\scripts\sshx.py"
R = "/home/mccxadmin/nv_ref"
N0, N1 = "10.10.142.231", "10.10.142.232"
shape = (sys.argv[1] if len(sys.argv) > 1 else "P8").upper()
port = {"P8": "29861", "P1": "29863"}[shape]

def sshx(host, cmd, timeout=900):
    p = subprocess.run([PY, SSHX, "run", host, cmd], capture_output=True, text=True, timeout=timeout, env=dict(os.environ))
    return [l for l in (p.stdout + p.stderr).splitlines() if l.strip() and "Error loading config" not in l]

# idle gate on both
for h in (N0, N1):
    busy = [l for l in sshx(h, "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>1000' | wc -l") if l.strip().isdigit()]
    if shape == "P1":   # P1 needs one free GPU per node; pin to GPU0 and do not require the whole box
        busy = ["0"]
    if busy and busy[0] != "0":
        print(f"ABORT: {h} has {busy[0]} GPU(s) in use"); sys.exit(3)
print("both idle, starting")

# node1 detached via its own ssh (from Windows), so it survives
sshx(N1, f"cd {R} && CUDA_VISIBLE_DEVICES=0 node_rank=1 MASTER_ADDR={N0} PORT={port} setsid nohup bash run_nccl_torchrun.sh {shape} > /tmp/nv_n1_{shape}.log 2>&1 < /dev/null & sleep 1; echo launched_n1", timeout=60)
time.sleep(12)
t0 = time.time()
out0 = sshx(N0, f"cd {R} && CUDA_VISIBLE_DEVICES=0 node_rank=0 MASTER_ADDR={N0} PORT={port} bash run_nccl_torchrun.sh {shape}", timeout=800)
wall = int(time.time() - t0)
print(f"=== torchrun {shape}: node0 wall={wall}s"); print("\n".join(out0))
time.sleep(4)
out1 = sshx(N1, f"cat /tmp/nv_n1_{shape}.log", timeout=60)
print("--- node1"); print("\n".join(out1))
