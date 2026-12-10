#!/bin/bash
# Read what the cluster knows about the two 33.x nodes: labels/annotations often carry the driver
# version and GPU capacity, which is enough to tell whether they are 3.3.8 candidates worth chasing.
for n in worker33081 worker33091 worker32004; do
  echo "=== $n"
  kubectl get node "$n" -o json 2>/dev/null | python3 -c '
import json, sys
d = json.load(sys.stdin)
md = d.get("metadata", {})
labels = md.get("labels", {}) or {}
ann = md.get("annotations", {}) or {}
cap = d.get("status", {}).get("capacity", {}) or {}
print("  labels:")
for k, v in sorted(labels.items()):
    if any(t in k.lower() for t in ("driver", "musa", "mtgpu", "mthreads", "gpu", "version")):
        print(f"    {k} = {v}")
print("  annotations:")
for k, v in sorted(ann.items()):
    if any(t in k.lower() for t in ("driver", "musa", "mtgpu", "mthreads", "version")):
        print(f"    {k} = {v}")
print("  gpu capacity:", {k: v for k, v in cap.items() if "gpu" in k.lower() or "mthreads" in k.lower()})
print("  kubelet:", d.get("status", {}).get("nodeInfo", {}).get("kubeletVersion"),
      "| os:", d.get("status", {}).get("nodeInfo", {}).get("osImage"))
' 2>/dev/null || echo "  (parse failed)"
done
