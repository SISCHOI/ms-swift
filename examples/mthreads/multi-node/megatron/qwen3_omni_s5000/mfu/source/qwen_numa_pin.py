"""Pin each rank to the CPUs that belong to its GPU's NUMA node.

The nodes report two NUMA domains: GPUs 0-3 sit with CPUs 0-63 and 128-191, GPUs 4-7 with 64-127,
192-238 and 240-255 (`mthreads-gmi topo -m`). A rank that runs on GPU 5 but lands on CPUs 0-63 pays
cross-node memory latency on every host-side operation, and this recipe has plenty of them: the TCP
helper threads, the data workers' audio decode, and the parameter/metadata traffic around each step.
The R74 report lists the same change at 56.305 -> 56.080 s (0.4%), measured together with its CPU-side
loss-position work.

This parses the affinity column for the current device, intersects it with the CPUs the process is
actually allowed to use, and calls os.sched_setaffinity. If anything does not parse it logs the
reason and leaves the affinity alone, so a wrong topo dump cannot make the run worse than the
baseline.

    QWEN_NUMA_PIN=1 (launcher knob NUMA_PIN=1)
"""
import os

_STATE = {"done": False}


def _enabled():
    return os.environ.get("QWEN_NUMA_PIN", "0") == "1"


def _expand(spec):
    """'0-63,128-191' -> {0..63, 128..191}."""
    cpus = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.update(range(int(lo), int(hi) + 1))
        else:
            cpus.add(int(part))
    return cpus


def _affinity_from_sysfs(device_index):
    """PCI bus id -> NUMA node -> cpulist, the mapping the host itself uses.

    Needed because the container remaps the visible device to GPU0, so `topo -m` inside a rank only
    ever shows one GPU and cannot say which NUMA node the *physical* device sits on. Every rank would
    otherwise bind to node 0.
    """
    import glob
    import re
    import subprocess

    bus = None
    out = subprocess.run(["mthreads-gmi", "-i", str(device_index), "-q"], capture_output=True,
                         text=True, timeout=60)
    if out.returncode != 0:
        raise RuntimeError(f"mthreads-gmi -i {device_index} -q rc={out.returncode}")
    for line in out.stdout.splitlines():
        if "Bus Id" in line or "Bus ID" in line or "bus id" in line.lower():
            match = re.search(r"([0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7])", line)
            if match:
                bus = match.group(1)
                break
    if bus is None:
        raise RuntimeError("PCI bus id not found in mthreads-gmi output")
    node_path = glob.glob(f"/sys/bus/pci/devices/*{bus}*/numa_node")
    if not node_path:
        raise RuntimeError(f"numa_node not found for PCI {bus}")
    node = int(open(node_path[0]).read().strip())
    if node < 0:
        raise RuntimeError(f"PCI {bus} reports no NUMA node ({node})")
    cpulist_path = f"/sys/devices/system/node/node{node}/cpulist"
    spec = open(cpulist_path).read().strip()
    return _expand(spec), f"node{node} {spec}"


def _affinity_for_device(device_index):
    try:
        return _affinity_from_sysfs(device_index)
    except Exception:  # noqa: BLE001
        pass
    import subprocess

    out = subprocess.run(["mthreads-gmi", "topo", "-m"], capture_output=True, text=True, timeout=60)
    if out.returncode != 0:
        raise RuntimeError(f"mthreads-gmi topo -m rc={out.returncode}")
    # The header row is 'GPU0 GPU1 ... NIC10 CPU Affinity NUMA Affinity': the words "CPU" and
    # "Affinity" split into two columns, so the CPU-affinity column index comes from the header, and
    # the device row is the line whose first field is exactly "GPU<index>".
    # Column offsets differ between the header (where "CPU Affinity" is two tokens) and the data
    # rows, so do not count columns: take the first field of the device row that looks like a CPU
    # list, e.g. "0-63,128-191".
    import re

    cpu_list = re.compile(r"^\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*$")
    found_row = False
    for line in out.stdout.splitlines():
        parts = line.split()
        if not parts or parts[0] != f"GPU{device_index}":
            continue
        found_row = True
        for part in parts[1:]:
            if cpu_list.match(part):
                return _expand(part), part
        # The header line also begins with "GPU0"; it has no numeric field, so keep looking.
    if found_row:
        raise RuntimeError(f"no CPU-affinity field in the GPU{device_index} row")
    raise RuntimeError(f"no topology row for GPU{device_index}")


def _current_device_index():
    """LOCAL_RANK first: at install time torch's current device is still 0 on every rank (the
    framework sets it later), which would bind ranks 4-7 to the wrong NUMA node."""
    local_rank = os.environ.get("LOCAL_RANK")
    if local_rank is not None:
        return int(local_rank)
    try:
        import torch
        import torch_musa  # noqa: F401
        return torch.musa.current_device()
    except Exception:  # noqa: BLE001
        return 0


def install():
    if not _enabled() or _STATE["done"]:
        return
    _STATE["done"] = True
    rank = os.environ.get("RANK", "?")
    try:
        device = _current_device_index()
        wanted, spec = _affinity_for_device(device)
        allowed = os.sched_getaffinity(0)
        usable = sorted(wanted & allowed)
        if not usable:
            print(f"QWEN_NUMA_PIN rank {rank}: GPU{device} affinity {spec} has no overlap with the "
                  f"process's allowed CPUs; leaving affinity alone", flush=True)
            return
        os.sched_setaffinity(0, usable)
        print(f"QWEN_NUMA_PIN rank {rank}: GPU{device} -> CPUs {spec} "
              f"({len(usable)} of {len(allowed)} allowed, {sorted(usable)[:4]}...)", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"QWEN_NUMA_PIN rank {rank}: binding skipped: {type(exc).__name__}: {str(exc)[:160]}",
              flush=True)
