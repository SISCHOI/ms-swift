#!/usr/bin/env python3
"""Issue 1 double-check driver: run the campaign's own run_probe_mccl32.sh on both nodes, synchronously,
each node via sshx.py (the hosts have no passwordless ssh between them, so the earlier background-launch
on node1 silently never started and node0 timed out at rendezvous).

Shape A = 8 procs/node (the shape that produced 'stack smashing' on 2026-12-02), Shape B = 1 proc/node.

    python dc_issue1.py A     # or B ; run from the Windows side
"""
import os
import subprocess
import sys
import time

PY = os.path.join(os.environ["LOCALAPPDATA"], r"Microsoft\WindowsApps\python3.13.exe")
SSHX = r"20261201\scripts\sshx.py"
R = "/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201"
NODES = {"0": "10.121.32.16", "1": "10.121.32.17"}
shape = (sys.argv[1] if len(sys.argv) > 1 else "A").upper()
nproc = 8 if shape == "A" else 1
tag = f"dc2_{shape}_p{nproc}_{time.strftime('%H%M%S')}"
port = "29793"


def sshx(host, cmd, timeout=900):
    env = dict(os.environ)
    p = subprocess.run([PY, SSHX, "run", host, cmd], capture_output=True, text=True, timeout=timeout, env=env)
    out = [l for l in (p.stdout + p.stderr).splitlines() if l.strip() and "Error loading config" not in l]
    return p.returncode, out


# node1 first, in the foreground but with its own timeout so it waits for node0's rendezvous
cmd1 = (f"cd {R} && node_rank=1 NNODES=2 NPROC={nproc} PORT={port} TAG={tag} MASTER_ADDR=10.121.32.16 "
        f"setsid nohup bash source/run_probe_mccl32.sh > /tmp/dc2_{shape}_n1.log 2>&1 < /dev/null & "
        f"sleep 2; echo started_n1")
rc1, o1 = sshx(NODES["1"], cmd1, timeout=60)
print("node1 launch:", o1)
time.sleep(15)
cmd0 = (f"cd {R} && node_rank=0 NNODES=2 NPROC={nproc} PORT={port} TAG={tag} MASTER_ADDR=10.121.32.16 "
        f"bash source/run_probe_mccl32.sh")
rc0, o0 = sshx(NODES["0"], cmd0, timeout=700)
print(f"=== shape {shape} (nproc={nproc}) tag={tag}")
print("node0:", "\n".join(o0))
time.sleep(5)
rcr, orr = sshx(NODES["1"], f"cat /tmp/dc2_{shape}_n1.log; echo ---; grep -a -c 'stack smashing' {R}/collect/probe_mccl32_{tag}/node1.log", timeout=60)
print("node1:", "\n".join(orr))
rcs, os_ = sshx(NODES["0"], f"echo smash0=$(grep -a -c 'stack smashing' {R}/collect/probe_mccl32_{tag}/node0.log); grep -a -h PROBE_RESULT {R}/collect/probe_mccl32_{tag}/node0.log | head -n 2; grep -a -h -e 'Using network' -e 'NET/IB :' {R}/collect/probe_mccl32_{tag}/node0.log | sed 's/^.*MCCL INFO //' | sort | uniq -c | head -n 3", timeout=60)
print("evidence:", "\n".join(os_))
