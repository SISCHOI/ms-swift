#!/usr/bin/env python3
"""Layer B driver: both platforms, plain python (no torchrun), via remote script files only.
   python dc_layerB.py <musa|cuda> <ORDER>"""
import os, subprocess, sys, time
PY = os.path.join(os.environ["LOCALAPPDATA"], r"Microsoft\WindowsApps\python3.13.exe")
SSHX = r"20261201\scripts\sshx.py"
PLAT, ORDER = sys.argv[1], sys.argv[2]

def sshx(host, cmd, timeout=400):
    try:
        p = subprocess.run([PY, SSHX, "run", host, cmd], capture_output=True, text=True, timeout=timeout, env=dict(os.environ))
        return [l for l in (p.stdout + p.stderr).splitlines() if l.strip() and "Error loading config" not in l]
    except subprocess.TimeoutExpired:
        return ["[sshx timeout]"]

if PLAT == "musa":
    N = {"0": "10.121.32.16", "1": "10.121.32.17"}
    S = "/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/three_issues/common_root"
    def run(rank, log, bg):
        inner = f"RANK={rank} ORDER={ORDER} bash {S}/layerB_musa.sh > {log} 2>&1"
        c = f"docker exec mccl_la bash -c '{inner}'"
        return (f"docker exec -d mccl_la bash -c '{inner}'", None) if bg else (c, None)
    KILL = "docker exec mccl_la bash -c 'pkill -9 -f probe_layerB' 2>/dev/null; true"
else:
    N = {"0": "10.10.142.231", "1": "10.10.142.232"}
    S = "/home/mccxadmin/nv_ref"
    def run(rank, log, bg):
        inner = f"RANK={rank} ORDER={ORDER} bash {S}/layerB_h200.sh > {log} 2>&1"
        return ((f"setsid nohup bash -c '{inner}' > /dev/null 2>&1 < /dev/null & sleep 1; echo launched"), None) if bg else (f"timeout 200 bash -c '{inner}'; echo rc=$?", None)
    KILL = "pkill -9 -f probe_layerB 2>/dev/null; true"

for h in N.values(): sshx(h, KILL)
time.sleep(1)
LOG1, LOG0 = f"/tmp/lb_{ORDER}.n1.log", f"/tmp/lb_{ORDER}.n0.log"
sshx(N["1"], run(1, LOG1, True)[0], timeout=30)
time.sleep(8)
t0 = time.time()
rc = sshx(N["0"], run(0, LOG0, False)[0], timeout=260)
print(f"=== layer B ({PLAT}, no torchrun) ORDER={ORDER} wall={int(time.time()-t0)}s {rc}")
for i, h in ((0, N["0"]), (1, N["1"])):
    cat = f"cat {LOG0 if i==0 else LOG1}" if PLAT != "musa" else f"docker exec mccl_la cat {'/tmp/lb_'+ORDER+'.n'+str(i)+'.log'}"
    out = [l for l in sshx(h, cat + " 2>/dev/null | grep -a -e STEP -e WARN -e ERROR -e Error -e error -e family -e nccl_pin | head -n 10 | cut -c1-200")]
    print(f"--- node{i}"); print("\n".join(out) if out else "(empty)")
for h in N.values(): sshx(h, KILL)
