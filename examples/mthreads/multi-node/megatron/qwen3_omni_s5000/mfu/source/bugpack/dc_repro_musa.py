#!/usr/bin/env python3
"""Cross-machine driver for repro_minimal.py on the MUSA pair, via containers with sshd on 2271.
   python dc_repro_musa.py <ORDER> <eager 0|1> <use_ib 0|1> [repeat]"""
import os, subprocess, sys, time
PROBE = os.environ.get("PROBE", "repro_minimal")
PY = os.path.join(os.environ["LOCALAPPDATA"], r"Microsoft\WindowsApps\python3.13.exe")
SSHX = r"20261201\scripts\sshx.py"
R = "/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201"
IMG = "dockerhub.kubekey.local/his-test/training-suite:v2.2.0"
N = {"0": "10.121.32.16", "1": "10.121.32.17"}
ORDER, EAGER, USE_IB = sys.argv[1], sys.argv[2], sys.argv[3]
REPEAT = int(sys.argv[4]) if len(sys.argv) > 4 else 1
OUT = f"{R}/three_issues/bugpack/logs"; TAG = f"xnode_{PROBE}_{ORDER}_e{EAGER}_ib{USE_IB}"
ssh_port = 2271

def sshx(host, cmd, timeout=400):
    try:
        p = subprocess.run([PY, SSHX, "run", host, cmd], capture_output=True, text=True, timeout=timeout, env=dict(os.environ))
        return [l for l in (p.stdout + p.stderr).splitlines() if l.strip() and "Error loading config" not in l]
    except subprocess.TimeoutExpired:
        return ["[sshx timeout]"]

for h in N.values():
    free = [l for l in sshx(h, f"bash {R}/three_issues/check_idle_musa.sh") if l.startswith("gpus_free=")]
    n = int(free[0].split("=")[1].split()[0]) if free else -1
    if n != 8: print(f"ABORT {h} gpus_free={n}"); sys.exit(3)
sshx(N["0"], f"mkdir -p {OUT}")
for i, h in N.items():
    sshx(h, f"docker rm -f mccl_rp >/dev/null 2>&1; docker run -d --name mccl_rp --runtime=mthreads --network=host --ipc=host --ulimit memlock=-1 --ulimit nofile=65536 --pids-limit 65536 --device=/dev/infiniband --hostname rp{i} -v {R}:{R} --entrypoint sleep {IMG} 20000 >/dev/null; echo up")
    sshx(h, f"docker exec mccl_rp bash -c \"mkdir -p /run/sshd /root/.ssh; chmod 700 /root/.ssh; ssh-keygen -A >/dev/null 2>&1; printf 'Port {ssh_port}\\nPermitRootLogin yes\\nPasswordAuthentication no\\nUsePAM no\\n' > /root/s.conf\"; docker exec -d mccl_rp /usr/sbin/sshd -f /root/s.conf")
time.sleep(2)
pub = [l for l in sshx(N["0"], "docker exec mccl_rp bash -c \"ssh-keygen -q -t ed25519 -N '' -f /root/.ssh/id_ed25519; cat /root/.ssh/id_ed25519.pub\"") if l.startswith("ssh-ed25519")]
for h in N.values():
    sshx(h, f"docker exec mccl_rp bash -c \"echo '{pub[0]}' >> /root/.ssh/authorized_keys; chmod 600 /root/.ssh/authorized_keys\"")
# node1 needs to reach node0's MASTER_PORT; torch's tcp:// rendezvous goes host->host via --network=host, fine.

KILL = "docker exec mccl_rp bash -c 'pkill -9 -f repro_minimal' 2>/dev/null"
results = []
for rep in range(1, REPEAT + 1):
    for h in N.values(): sshx(h, KILL)
    time.sleep(1)
    port = 29700 + rep * 3 + int(USE_IB)
    vtag = os.environ.get("V", "")
    devs = os.environ.get("DEVS", "0,1"); mode = os.environ.get("MODE", "with_barrier"); setdev = os.environ.get("SETDEV", "1"); fdev = os.environ.get("FORCED_DEV", "0"); pol = os.environ.get("POLICY", "none")
    n1 = f"MODE={mode} DEVS={devs} POLICY={pol} FORCED_DEV={fdev} SETDEV={setdev} PROBE={PROBE} V={vtag} RANK=1 ORDER={ORDER} EAGER={EAGER} USE_IB={USE_IB} MASTER_PORT={port} bash {R}/three_issues/bugpack/repro_xnode_musa.sh > {OUT}/{TAG}.r{rep}.n1.log 2>&1"
    # SKEW_S: delay ONE rank's entry into the rendezvous (simulates a slow/cold node). Default 0.
    # SKEW_WHO: which rank is delayed (1 = rank 1 late, as in a node1-first launch where node1 is cold;
    #            0 = rank 0 late). Last night's failing run had rank 1 entering ~30 s after rank 0.
    skew = int(os.environ.get("SKEW_S", "0")); skew_who = os.environ.get("SKEW_WHO", "1")
    n1_cmd = f"sleep {skew}; {n1}" if skew_who == "1" else n1
    sshx(N["1"], f"docker exec -d mccl_rp bash -c '{n1_cmd}'")
    time.sleep(3)
    n0 = f"MODE={mode} DEVS={devs} POLICY={pol} FORCED_DEV={fdev} SETDEV={setdev} PROBE={PROBE} V={vtag} RANK=0 ORDER={ORDER} EAGER={EAGER} USE_IB={USE_IB} MASTER_PORT={port} bash {R}/three_issues/bugpack/repro_xnode_musa.sh > {OUT}/{TAG}.r{rep}.n0.log 2>&1"
    if skew_who == "0":
        sshx(N["0"], f"docker exec -d mccl_rp bash -c '{n0}'", timeout=30)
        time.sleep(3 + skew)
        wall = 3 + skew
    else:
        t0 = time.time()
        sshx(N["0"], f"docker exec mccl_rp bash -c 'timeout 200 bash -c \"{n0}\"'", timeout=260)
        wall = int(time.time() - t0)
    done0 = [l for l in sshx(N["0"], f"grep -c DONE {OUT}/{TAG}.r{rep}.n0.log") if l.strip().isdigit()]
    done1 = [l for l in sshx(N["0"], f"grep -c DONE {OUT}/{TAG}.r{rep}.n1.log") if l.strip().isdigit()]
    verdict = "PASS" if done0 and done0[0] == "1" and done1 and done1[0] == "1" else "FAIL"
    results.append(verdict)
    key0 = [l for l in sshx(N["0"], f"grep -a -e '\\] rank=' -e 'Error' -e 'WARN' {OUT}/{TAG}.r{rep}.n0.log | sed 's/^.*\\(MCCL\\|\\]\\|rank0\\)/\\1/' | head -n 6 | cut -c1-170")]
    print(f"--- rep{rep}: {verdict} wall={wall}s"); print("\n".join(key0))
    for h in N.values(): sshx(h, KILL)
print(f"=== {TAG}: {results.count('PASS')}/{REPEAT} PASS")
for h in N.values():
    sshx(h, "docker rm -f mccl_rp >/dev/null 2>&1")
