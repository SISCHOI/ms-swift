#!/usr/bin/env python3
"""Two-node torchrun on H200 via a remote script file (avoids nested-quote breakage over the pty)."""
import os, subprocess, sys, time
PY = os.path.join(os.environ["LOCALAPPDATA"], r"Microsoft\WindowsApps\python3.13.exe")
SSHX = r"20261201\scripts\sshx.py"
R = "/home/mccxadmin/nv_ref"
N0, N1 = "10.10.142.231", "10.10.142.232"
shape = (sys.argv[1] if len(sys.argv) > 1 else "P1").upper()
port = {"P8": "29941", "P1": "29943"}[shape]
LOG = f"/tmp/nv_steps_{shape}"

def sshx(host, cmd, timeout=300):
    try:
        p = subprocess.run([PY, SSHX, "run", host, cmd], capture_output=True, text=True, timeout=timeout, env=dict(os.environ))
        return [l for l in (p.stdout + p.stderr).splitlines() if l.strip() and "Error loading config" not in l]
    except subprocess.TimeoutExpired:
        return ["[sshx timeout]"]

for h in (N0, N1):
    sshx(h, "bash /home/mccxadmin/nv_ref/clean_ours_nv.sh >/dev/null 2>&1")
    busy = [l for l in sshx(h, "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>1000' | wc -l") if l.strip().isdigit()]
    if shape == "P8" and busy and busy[0] != "0":
        print(f"ABORT: {h} has {busy[0]} GPU(s) in use"); sys.exit(3)

sshx(N1, f"NODE_RANK=1 PORT={port} SHAPE={shape} setsid nohup bash {R}/nv_steps_node.sh > {LOG}.n1.log 2>&1 < /dev/null & sleep 1; echo launched_n1", timeout=60)
time.sleep(6)
t0 = time.time()
sshx(N0, f"NODE_RANK=0 PORT={port} SHAPE={shape} timeout 180 bash {R}/nv_steps_node.sh > {LOG}.n0.log 2>&1; echo rc=$?", timeout=240)
print(f"=== {shape}: node0 wall={int(time.time()-t0)}s")
for h, tag in ((N0, "n0"), (N1, "n1")):
    out = sshx(h, f"echo lines=$(wc -l < {LOG}.{tag}.log); grep -a -e nccl_pin -e STEP -e 'NCCL WARN' -e 'NCCL ERROR' -e Init -e 'NCCL WARN' -e 'NCCL ERROR' -e 'Using network' -e 'NET/IB : Using' -e 'NET/IB: Using' -e 'Bootstrap' -e 'Connect' -e 'error' {LOG}.{tag}.log | sed 's/^.*\\(NCCL\\|rank\\)/\\1/' | sort | uniq -c | sort -rn | head -n 8 | cut -c1-200; echo ---; tail -n 3 {LOG}.{tag}.log | cut -c1-180", timeout=60)
    print(f"--- {tag} ({h})"); print("\n".join(out))
for h in (N0, N1):
    sshx(h, "bash /home/mccxadmin/nv_ref/clean_ours_nv.sh >/dev/null 2>&1")
