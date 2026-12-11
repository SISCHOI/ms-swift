#!/usr/bin/env python3
"""Drive layer A on the MUSA pair (32.16/.17, containers, no passwordless ssh between hosts -> both
driven from here). Two long-lived containers with sshd on 2261, torchrun inside.

    python dc_layerA_musa.py <ORDER> <NPROC>      e.g.  p2p_first 1   /   ar_first 1  /  p2p_first 8
"""
import os, subprocess, sys, time
PY = os.path.join(os.environ["LOCALAPPDATA"], r"Microsoft\WindowsApps\python3.13.exe")
SSHX = r"20261201\scripts\sshx.py"
R = "/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201"
IMG = "dockerhub.kubekey.local/his-test/training-suite:v2.2.0"
N = {"0": "10.121.32.16", "1": "10.121.32.17"}
PORT_SSH = 2261
ORDER = sys.argv[1] if len(sys.argv) > 1 else "p2p_first"
NPROC = sys.argv[2] if len(sys.argv) > 2 else "1"
MASTER_PORT = {"p2p_first": "29961", "ar_first": "29963"}[ORDER] + NPROC[-1]

def sshx(host, cmd, timeout=400):
    try:
        p = subprocess.run([PY, SSHX, "run", host, cmd], capture_output=True, text=True, timeout=timeout, env=dict(os.environ))
        return [l for l in (p.stdout + p.stderr).splitlines() if l.strip() and "Error loading config" not in l]
    except subprocess.TimeoutExpired:
        return ["[sshx timeout]"]

# idle gate via the quoting-safe helper (nested $(...) in a one-liner reports fake counts)
for h in N.values():
    free = [l for l in sshx(h, f"bash {R}/three_issues/check_idle_musa.sh") if l.startswith("gpus_free=")]
    n_free = int(free[0].split("=")[1].split()[0]) if free else -1
    if n_free != 8:
        print(f"ABORT: {h} gpus_free={n_free}"); sys.exit(3)
sshx(N["0"], f"mkdir -p {R}/three_issues/common_root")
for i, h in N.items():
    sshx(h, f"docker rm -f mccl_la >/dev/null 2>&1; docker run -d --name mccl_la --runtime=mthreads --network=host --ipc=host --ulimit memlock=-1 --ulimit nofile=65536 --pids-limit 65536 --device=/dev/infiniband --hostname la{i} -v {R}:{R} --entrypoint sleep {IMG} 20000 >/dev/null; echo up")
    sshx(h, f"docker exec mccl_la bash -c \"mkdir -p /run/sshd /root/.ssh; chmod 700 /root/.ssh; ssh-keygen -A >/dev/null 2>&1; printf 'Port {PORT_SSH}\\nPermitRootLogin yes\\nPasswordAuthentication no\\nUsePAM no\\n' > /root/s.conf\"; docker exec -d mccl_la /usr/sbin/sshd -f /root/s.conf")
time.sleep(2)
pub = [l for l in sshx(N["0"], "docker exec mccl_la bash -c \"ssh-keygen -q -t ed25519 -N '' -f /root/.ssh/id_ed25519; cat /root/.ssh/id_ed25519.pub\"") if l.startswith("ssh-ed25519")]
for h in N.values():
    sshx(h, f"docker exec mccl_la bash -c \"echo '{pub[0]}' >> /root/.ssh/authorized_keys; chmod 600 /root/.ssh/authorized_keys\"")
# copy probe into the trial dir so the container sees it
sshx(N["0"], f"test -f {R}/three_issues/common_root/probe_layerA.py || echo MISSING_PROBE")
time.sleep(1)
print("ssh:", sshx(N["0"], f"docker exec mccl_la ssh -p {PORT_SSH} -o BatchMode=yes -o StrictHostKeyChecking=no root@{N['1']} hostname 2>&1 | tail -n1"))

INNER = ("cd {R}/three_issues/common_root && export PATH=/usr/local/openmpi/bin:$PATH BACKEND=mccl ORDER={ORDER} "
         "MCCL_SOCKET_IFNAME=bond0 MCCL_IB_HCA=mlx5_4:1 MCCL_IB_GID_INDEX=3 MCCL_IB_ROCE_VERSION_NUM=2 MCCL_DEBUG=WARN "
         "torchrun --nnodes 2 --node_rank {{R}} --nproc_per_node {NP} --master_addr {N0} --master_port {MP} probe_layerA.py").format(
         R=R, ORDER=ORDER, NP=NPROC, N0=N["0"], MP=MASTER_PORT)
# node1 detached (torchrun on node0 ssh's into it via plm; run detached inside the container)
sshx(N["1"], f"docker exec -d mccl_la bash -c '{INNER.format(R=1)} > /tmp/la_{ORDER}_{NPROC}.n1.log 2>&1'")
time.sleep(5)
t0 = time.time()
out0 = sshx(N["0"], f"docker exec mccl_la bash -c 'timeout 240 bash -c \"{INNER.format(R=0)}\" > /tmp/la_{ORDER}_{NPROC}.n0.log 2>&1; echo rc=$?'", timeout=300)
print(f"=== MUSA layer A: ORDER={ORDER} NPROC={NPROC} wall={int(time.time()-t0)}s {out0}")
for i, h in N.items():
    out = sshx(h, f"grep -a -e STEP -e 'WARN' -e 'ERROR' -e 'Error' -e 'error' /tmp/la_{ORDER}_{NPROC}.n{i}.log 2>/dev/null | sed 's/^.*\\(NCCL\\|MCCL\\|STEP\\)/\\1/' | sort | uniq -c | sort -rn | head -n 12 | cut -c1-200")
    print(f"--- node{i}"); print("\n".join(out))
if os.environ.get("KEEP") != "1":
    for h in N.values():
        sshx(h, "docker exec mccl_la bash -c 'pkill -9 -f probe_layerA; pkill -9 -f torchrun' 2>/dev/null; docker rm -f mccl_la >/dev/null 2>&1; echo cleaned")
