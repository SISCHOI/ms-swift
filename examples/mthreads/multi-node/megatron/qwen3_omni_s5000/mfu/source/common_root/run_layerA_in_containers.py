#!/usr/bin/env python3
"""Layer A inside the running mccl_la containers, via the remote script file (no inline export chains).
   python run_layerA_in_containers.py <ORDER> <NPROC>"""
import os, subprocess, sys, time
PY = os.path.join(os.environ["LOCALAPPDATA"], r"Microsoft\WindowsApps\python3.13.exe")
SSHX = r"20261201\scripts\sshx.py"
R = "/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201"
N = {"0": "10.121.32.16", "1": "10.121.32.17"}
ORDER = sys.argv[1]; NPROC = sys.argv[2]
MP = {"p2p_first": "2997", "ar_first": "2998"}[ORDER] + NPROC[-1]
LOG = f"/tmp/la_{ORDER}_{NPROC}"

def sshx(host, cmd, timeout=400):
    try:
        p = subprocess.run([PY, SSHX, "run", host, cmd], capture_output=True, text=True, timeout=timeout, env=dict(os.environ))
        return [l for l in (p.stdout + p.stderr).splitlines() if l.strip() and "Error loading config" not in l]
    except subprocess.TimeoutExpired:
        return ["[sshx timeout]"]

KILL = "docker exec mccl_la bash -c 'pkill -9 -f probe_layerA; pkill -9 -f torchrun' 2>/dev/null"
for h in N.values(): sshx(h, KILL)
time.sleep(1)
# node1 detached, logs to a file on the shared NFS so the host can read it too
OUT = f"{R}/three_issues/common_root/logs"; sshx(N["0"], f"mkdir -p {OUT}")
# node1 detached; torchrun on a cold container needs ~40 s to import torch, so give it a real head
# start before node0 begins its own rendezvous window.
n1 = f"NODE_RANK=1 ORDER={ORDER} NPROC={NPROC} MASTER_PORT={MP} bash {R}/three_issues/common_root/layerA_node.sh > {OUT}/{ORDER}_{NPROC}.n1.log 2>&1"
sshx(N["1"], f"docker exec -d mccl_la bash -c '{n1}'")
time.sleep(45)
t0 = time.time()
n0 = f"NODE_RANK=0 ORDER={ORDER} NPROC={NPROC} MASTER_PORT={MP} timeout 240 bash {R}/three_issues/common_root/layerA_node.sh > {OUT}/{ORDER}_{NPROC}.n0.log 2>&1; echo rc=$?"
rc = sshx(N["0"], f"docker exec mccl_la bash -c '{n0}'", timeout=300)
print(f"=== MUSA layer A: ORDER={ORDER} NPROC={NPROC} wall={int(time.time()-t0)}s {rc}")
for i in (0, 1):
    out = sshx(N["0"], f"grep -a -e STEP -e WARN -e ERROR -e Error -e error -e family {OUT}/{ORDER}_{NPROC}.n{i}.log 2>/dev/null | sed 's/^.*\\(MCCL\\|STEP\\|\\[rank\\)/\\1/' | sort | uniq -c | sort -rn | head -n 10 | cut -c1-210")
    print(f"--- node{i}"); print("\n".join(out) if out else "(empty)")
for h in N.values(): sshx(h, KILL)
