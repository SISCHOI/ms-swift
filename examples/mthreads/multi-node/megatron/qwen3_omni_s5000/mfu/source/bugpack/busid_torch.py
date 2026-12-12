import torch, torch_musa
n = torch.musa.device_count()
print(f"device_count={n}")
for i in range(min(n, 3)):
    p = torch.musa.get_device_properties(i)
    print("  musa:%d name=%s pci_bus_id=%s pci_device_id=%s uuid=%s" % (
        i, getattr(p, "name", None), getattr(p, "pci_bus_id", None),
        getattr(p, "pci_device_id", None), str(getattr(p, "uuid", None))[:40]))
