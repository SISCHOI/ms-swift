#!/usr/bin/env python3
"""Run the CATCH_SMASH variant on both nodes, then pull the __stack_chk_fail return addresses and
resolve them to libmccl symbols. Two nodes driven from here (no passwordless ssh between them)."""
import os, subprocess, sys, time
PY = os.path.join(os.environ["LOCALAPPDATA"], r"Microsoft\WindowsApps\python3.13.exe")
SSHX = r"20261201\scripts\sshx.py"
R = "/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201"
NODES = {"0": "10.121.32.16", "1": "10.121.32.17"}
tag = f"catch_{time.strftime('%H%M%S')}"; port = "29795"; nproc = 8
def sshx(host, cmd, timeout=900):
    p = subprocess.run([PY, SSHX, "run", host, cmd], capture_output=True, text=True, timeout=timeout, env=dict(os.environ))
    return [l for l in (p.stdout + p.stderr).splitlines() if l.strip() and "Error loading config" not in l]
# idle gate
for h in NODES.values():
    free = [l for l in sshx(h, f"bash {R}/three_issues/check_idle_musa.sh") if l.startswith("gpus_free=")]
    if not free or int(free[0].split("=")[1].split()[0]) != 8:
        print(f"ABORT {h} {free}"); sys.exit(3)
cmd1 = (f"cd {R} && node_rank=1 NNODES=2 NPROC={nproc} PORT={port} TAG={tag} MASTER_ADDR=10.121.32.16 "
        f"setsid nohup bash source/run_probe_mccl32_catch.sh > /tmp/catch_n1.log 2>&1 < /dev/null & sleep 2; echo started_n1")
print("node1:", sshx(NODES["1"], cmd1, timeout=60))
time.sleep(15)
cmd0 = (f"cd {R} && node_rank=0 NNODES=2 NPROC={nproc} PORT={port} TAG={tag} MASTER_ADDR=10.121.32.16 "
        f"bash source/run_probe_mccl32_catch.sh")
t0 = time.time(); out0 = sshx(NODES["0"], cmd0, timeout=700); print(f"node0 wall={int(time.time()-t0)}s"); print("\n".join(out0))
time.sleep(8)
out = f"{R}/collect/probe_mccl32_{tag}"
for i, h in NODES.items():
    r = sshx(h, f"echo smash=$(grep -a -c 'stack smashing' {out}/node{i}.log) catch=$(grep -a -c CATCH_SMASH {out}/node{i}.log); grep -a CATCH_SMASH {out}/node{i}.log | head -n 4 | cut -c1-220; echo ---; grep -a -e 'Init COMPLETE' -e 'NET/IB :' -e 'Using network' {out}/node{i}.log | sed 's/^.*MCCL INFO //' | sort | uniq -c | sort -rn | head -n 4 | cut -c1-160", timeout=60)
    print(f"=== node{i}"); print("\n".join(r))
print(f"TAG={tag}")
