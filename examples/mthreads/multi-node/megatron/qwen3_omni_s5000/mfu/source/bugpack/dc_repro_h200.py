#!/usr/bin/env python3
"""Cross-machine driver for repro_minimal.py on the H200 pair (hosts, no container, they have passwordless ssh).
   python dc_repro_h200.py <ORDER> <eager 0|1> <setdev 0|1> [repeat]"""
import os, subprocess, sys, time
PROBE = os.environ.get("PROBE", "repro_minimal")
PY = os.path.join(os.environ["LOCALAPPDATA"], r"Microsoft\WindowsApps\python3.13.exe")
SSHX = r"20261201\scripts\sshx.py"
R = "/home/mccxadmin/nv_ref"
N = {"0": "10.10.142.231", "1": "10.10.142.232"}
ORDER, EAGER, SETDEV = sys.argv[1], sys.argv[2], sys.argv[3]
REPEAT = int(sys.argv[4]) if len(sys.argv) > 4 else 1
MODE = os.environ.get("MODE", "with_barrier"); PRE_CUR = os.environ.get("PRE_CUR", "0"); DEV_OBJ = os.environ.get("DEV_OBJ", "0"); TMO = os.environ.get("TIMEOUT", "40"); STEP = os.environ.get("STEP", "0")
OUT = f"{R}/logs"; TAG = f"h200_{PROBE}_{ORDER}_e{EAGER}_s{SETDEV}"

def sshx(host, cmd, timeout=400):
    try:
        p = subprocess.run([PY, SSHX, "run", host, cmd], capture_output=True, text=True, timeout=timeout, env=dict(os.environ))
        return [l for l in (p.stdout + p.stderr).splitlines() if l.strip() and "Error loading config" not in l]
    except subprocess.TimeoutExpired:
        return ["[sshx timeout]"]

for h in N.values():
    busy = [l for l in sshx(h, "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>1000' | wc -l") if l.strip().isdigit()]
    if busy and busy[0] != "0": print(f"ABORT {h} busy={busy[0]}"); sys.exit(3)
for h in N.values(): sshx(h, f"mkdir -p {OUT}")   # both nodes: node1 writes its own log and launcher there
KILL = "pkill -9 -f repro_minimal 2>/dev/null; true"
results = []
for rep in range(1, REPEAT + 1):
    for h in N.values(): sshx(h, KILL)
    time.sleep(1)
    port = 29720 + rep * 3
    # write node1's command into a file, then nohup the file: no nested quotes through the pty
    n1_inner = (f"STEP={STEP} PRE_CUR={PRE_CUR} DEV_OBJ={DEV_OBJ} TIMEOUT={TMO} MODE={MODE} PROBE={PROBE} RANK=1 ORDER={ORDER} EAGER={EAGER} SETDEV={SETDEV} MASTER_PORT={port} "
                f"bash {R}/repro_xnode_h200.sh > {OUT}/{TAG}.r{rep}.n1.log 2>&1")
    sshx(N["1"], f"printf '%s\\n' '{n1_inner}' > {OUT}/n1.sh; chmod +x {OUT}/n1.sh; setsid {OUT}/n1.sh > /dev/null 2>&1 < /dev/null & sleep 2; echo launched pgrep=$(pgrep -fc repro_minimal)", timeout=30)
    time.sleep(10)
    n0 = f"STEP={STEP} PRE_CUR={PRE_CUR} DEV_OBJ={DEV_OBJ} TIMEOUT={TMO} MODE={MODE} PROBE={PROBE} RANK=0 ORDER={ORDER} EAGER={EAGER} SETDEV={SETDEV} MASTER_PORT={port} bash {R}/repro_xnode_h200.sh > {OUT}/{TAG}.r{rep}.n0.log 2>&1"
    t0 = time.time()
    sshx(N["0"], f"timeout 200 bash -c '{n0}'; echo rc=$?", timeout=260)
    wall = int(time.time() - t0)
    # rank1's log lives on node1; count DONE there, not on node0
    d0 = [l for l in sshx(N["0"], f"grep -c DONE {OUT}/{TAG}.r{rep}.n0.log") if l.strip().isdigit()]
    d1 = [l for l in sshx(N["1"], f"grep -c DONE {OUT}/{TAG}.r{rep}.n1.log") if l.strip().isdigit()]
    verdict = "PASS" if d0 and d0[0] == "1" and d1 and d1[0] == "1" else "FAIL"
    results.append(verdict)
    key = [l for l in sshx(N["0"], f"grep -a -e '\\] rank=' -e 'Error' -e 'WARN' -e 'Guessing' {OUT}/{TAG}.r{rep}.n0.log | sed 's/^.*\\(NCCL\\|\\]\\|rank0\\|.*UserWarning\\)/\\1/' | head -n 7 | cut -c1-170")]
    print(f"--- rep{rep}: {verdict} wall={wall}s"); print("\n".join(key))
    for h in N.values(): sshx(h, KILL)
print(f"=== {TAG}: {results.count('PASS')}/{REPEAT} PASS")
