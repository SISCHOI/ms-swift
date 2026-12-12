#!/bin/bash
# What is the physical busId of device 0 and device 1 on THIS host? Same model hosts usually have the
# same PCI topology, so busId 3000 on both nodes is the SAME slot, not the same card.
echo "host=$(hostname)"
mthreads-gmi --show-gpu --format=csv,noheader 2>/dev/null | head -n 3 | cut -c1-160
echo "--- bus ids via torch (inside container):"
python3 - <<'PY' 2>/dev/null || echo "(no torch on host)"
import torch, torch_musa
for i in range(torch.musa.device_count()):
    p = torch.musa.get_device_properties(i)
    print(f"  musa:{i}  name={p.name}  pci_bus_id={getattr(p,'pci_bus_id',None)}  pci={getattr(p,'pci_device_id',None)} total={p.total_memory>>30}GiB")
PY
echo "--- PCI devices (MUSA) on host:"; lspci 2>/dev/null | grep -i -e "mthreads" -e "musa" -e "display" -e "3d" | head -n 10 | cut -c1-120
