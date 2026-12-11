#!/usr/bin/env python3
"""Minimal two-node torchrun P1 on the H200s, no wrapper scripts: raw torchrun on each side,
node1 detached, node0 foreground with a hard timeout, full log pulled back."""
import os, subprocess, sys, time

PY = os.path.join(os.environ["LOCALAPPDATA"], r"Microsoft\WindowsApps\python3.13.exe")
SSHX = r"20261201\scripts\sshx.py"
R = "/home/mccxadmin/nv_ref"
N0, N1 = "10.10.142.231", "10.10.142.232"
PORT = "29871"

def sshx(host, cmd, timeout=300):
    try:
        p = subprocess.run([PY, SSHX, "run", host, cmd], capture_output=True, text=True, timeout=timeout, env=dict(os.environ))
        return [l for l in (p.stdout + p.stderr).splitlines() if l.strip() and "Error loading config" not in l]
    except subprocess.TimeoutExpired:
        return ["[sshx timeout]"]

env = ("NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET "
       "NCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_2,mlx5_5,mlx5_6,mlx5_7 "
       "NCCL_SOCKET_IFNAME=bond0 CUDA_VISIBLE_DEVICES=0 PATH=/home/mccxadmin/.local/bin:/usr/local/bin:$PATH ")
cmd = (f"cd {R} && {env} torchrun --nnodes 2 --node_rank {{R}} --nproc_per_node 1 "
       f"--master_addr {N0} --master_port {PORT} probe_nccl16.py")

print("node1 (detached):", sshx(N1, cmd.format(R=1) + f" > /tmp/nv_p1_raw.n1.log 2>&1 < /dev/null & sleep 1; echo launched", timeout=60))
time.sleep(8)
t0 = time.time()
out0 = sshx(N0, f"timeout 150 bash -c '{cmd.format(R=0)}' > /tmp/nv_p1_raw.n0.log 2>&1; echo rc=$?", timeout=200)
print(f"node0 wall={int(time.time()-t0)}s, {len(out0)} lines")
out0b = sshx(N0, "wc -l /tmp/nv_p1_raw.n0.log; grep -a -e PROBE_RESULT -e WARN -e ERROR -e 'Using network' -e 'NET/IB : Using' -e 'NET/IB: Using' -e Connect /tmp/nv_p1_raw.n0.log | sed 's/^.*NCCL //' | sort | uniq -c | sort -rn | head -n 10; echo ---; tail -n 4 /tmp/nv_p1_raw.n0.log", timeout=60); print("\n".join(out0 + out0b))
out1 = sshx(N1, "grep -a -e PROBE_RESULT -e WARN -e ERROR -e 'Using network' -e 'NET/IB : Using' -e 'NET/IB: Using' /tmp/nv_p1_raw.n1.log | sed 's/^.*NCCL //' | sort | uniq -c | sort -rn | head -n 8; echo ---; tail -n 3 /tmp/nv_p1_raw.n1.log", timeout=60)
print("node1:"); print("\n".join(out1))
for h in (N0, N1):
    sshx(h, "bash /home/mccxadmin/nv_ref/clean_ours_nv.sh >/dev/null 2>&1; echo cleaned", timeout=60)
