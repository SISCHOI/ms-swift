#!/usr/bin/env python3
"""Layer A on the H200 pair (CUDA/nccl), same probe, same timing discipline as the MUSA driver.
   python run_layerA_h200.py <ORDER> <NPROC>"""
import os, subprocess, sys, time
PY = os.path.join(os.environ["LOCALAPPDATA"], r"Microsoft\WindowsApps\python3.13.exe")
SSHX = r"20261201\scripts\sshx.py"
R = "/home/mccxadmin/nv_ref"
N = {"0": "10.10.142.231", "1": "10.10.142.232"}
ORDER = sys.argv[1]; NPROC = sys.argv[2]
MP = {"p2p_first": "2999", "ar_first": "2995"}[ORDER] + NPROC[-1]
LOG = f"/tmp/h200_la_{ORDER}_{NPROC}"

def sshx(host, cmd, timeout=400):
    try:
        p = subprocess.run([PY, SSHX, "run", host, cmd], capture_output=True, text=True, timeout=timeout, env=dict(os.environ))
        return [l for l in (p.stdout + p.stderr).splitlines() if l.strip() and "Error loading config" not in l]
    except subprocess.TimeoutExpired:
        return ["[sshx timeout]"]

for h in N.values():
    free = [l for l in sshx(h, "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>1000' | wc -l") if l.strip().isdigit()]
    if free and free[0] != "0":
        print(f"ABORT: {h} has {free[0]} GPU(s) in use"); sys.exit(3)
KILL = "pkill -9 -f probe_layerA; pkill -9 -f 'torchrun --nnodes 2' 2>/dev/null"
for h in N.values(): sshx(h, KILL)
time.sleep(1)
n1 = f"NODE_RANK=1 ORDER={ORDER} NPROC={NPROC} MASTER_PORT={MP} setsid nohup bash {R}/layerA_node_h200.sh > {LOG}.n1.log 2>&1 < /dev/null &"
sshx(N["1"], n1 + " sleep 1; echo launched_n1", timeout=30)
time.sleep(12)
t0 = time.time()
n0 = f"NODE_RANK=0 ORDER={ORDER} NPROC={NPROC} MASTER_PORT={MP} timeout 300 bash {R}/layerA_node_h200.sh > {LOG}.n0.log 2>&1; echo rc=$?"
rc = sshx(N["0"], n0, timeout=360)
print(f"=== CUDA layer A: ORDER={ORDER} NPROC={NPROC} wall={int(time.time()-t0)}s {rc}")
for i, h in ((0, N["0"]), (1, N["1"])):
    out = sshx(h, f"grep -a -e STEP -e WARN -e ERROR -e Error -e error -e family {LOG}.n{i}.log 2>/dev/null | sed 's/^.*\\(NCCL\\|STEP\\|\\[rank\\)/\\1/' | sort | uniq -c | sort -rn | head -n 10 | cut -c1-210")
    print(f"--- node{i}"); print("\n".join(out) if out else "(empty)")
for h in N.values(): sshx(h, KILL)
