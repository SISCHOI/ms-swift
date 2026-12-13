#!/usr/bin/env python3
"""Issue 1, control C: does a 2-rank (1 per node) RoCE communicator work at all on this pair?
Uses the path that worked on 2026-12-10: two long-lived containers with sshd, mpirun inside.
If this passes while shape B (torchrun, 1 proc/node) fails, shape B's failure is a torchrun/bootstrap
issue, not 'RoCE with 1 proc/node is broken'."""
import os, subprocess, sys, time

PY = os.path.join(os.environ["LOCALAPPDATA"], r"Microsoft\WindowsApps\python3.13.exe")
SSHX = r"20261201\scripts\sshx.py"
R = "/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201"
IMG = "dockerhub.kubekey.local/his-test/training-suite:v2.2.0"
N = {"0": "10.121.32.16", "1": "10.121.32.17"}

def sshx(host, cmd, timeout=600):
    p = subprocess.run([PY, SSHX, "run", host, cmd], capture_output=True, text=True, timeout=timeout, env=dict(os.environ))
    return [l for l in (p.stdout + p.stderr).splitlines() if l.strip() and "Error loading config" not in l]

for i, h in N.items():
    sshx(h, f"docker rm -f mccl_p2p >/dev/null 2>&1; docker run -d --name mccl_p2p --runtime=mthreads --network=host --ipc=host --ulimit memlock=-1 --ulimit nofile=65536 --pids-limit 65536 --device=/dev/infiniband --hostname ctl{i} -v {R}:{R} --entrypoint sleep {IMG} 20000 >/dev/null; echo up")
head_out = sshx(N["0"], f"bash {R}/source/setup_mccl_ssh.sh head 2>&1 | tail -n 3")
sshx(N["1"], f"bash {R}/source/setup_mccl_ssh.sh peer 2>&1 | tail -n 1")
time.sleep(2)
pub = [l for l in head_out if l.lstrip().startswith("ssh-ed25519")] or \
      [l for l in sshx(N["0"], "docker exec mccl_p2p cat /root/.ssh/id_ed25519.pub") if l.startswith("ssh-ed25519")]
print("pubkey found:", bool(pub))
if not pub:
    print("head output was:", head_out); sys.exit(2)
sshx(N["1"], f"bash {R}/source/setup_mccl_ssh.sh peer '{pub[0].lstrip()}' 2>&1 | tail -n 1")
for h in N.values():
    sshx(h, f"bash {R}/source/start_sshd_persist.sh 2>&1 | tail -n 1")
time.sleep(2)
print("ssh check:", sshx(N["0"], "docker exec mccl_p2p bash -c 'ssh -p 2222 -o BatchMode=yes -o StrictHostKeyChecking=no root@10.121.32.17 hostname'"))
# 2-rank pair via mpirun inside the container, same env as the working 12/10 run
cmd = (f"docker exec mccl_p2p bash -c 'export PATH=/usr/local/openmpi/bin:$PATH; export LD_LIBRARY_PATH=/usr/local/musa/lib:/usr/local/openmpi/lib:$LD_LIBRARY_PATH; "
       f"mpirun --allow-run-as-root --host 10.121.32.16:1,10.121.32.17:1 -np 2 --map-by ppr:1:node --oversubscribe --mca plm_rsh_args \"-p 2222\" --mca btl_tcp_if_include bond0 "
       f"-x MCCL_PROTOS=2 -x MCCL_ALGOS=1 -x MCCL_BUFFSIZE=41943040 -x MCCL_IB_GID_INDEX=3 -x MCCL_CROSS_NIC=1 -x MUSA_USERQ=1 -x MCCL_NET_SHARED_BUFFERS=0 -x PATH -x LD_LIBRARY_PATH "
       f"-x MUSA_VISIBLE_DEVICES=0 -x MCCL_DEBUG=INFO -x MCCL_DEBUG_SUBSYS=INIT,NET /usr/local/musa/mccl_test/sendrecv_perf -b 32M -e 32M -f 2 -g 1' 2>&1 | grep -a -E 'via NET|^ +33554432 |Using network|error|Error' | head -n 6")
print("=== control C: mpirun 2-rank (1/node), mccl-test")
print("\n".join(sshx(N["0"], cmd)))
for h in N.values():
    sshx(h, "docker rm -f mccl_p2p >/dev/null 2>&1; echo cleaned")
