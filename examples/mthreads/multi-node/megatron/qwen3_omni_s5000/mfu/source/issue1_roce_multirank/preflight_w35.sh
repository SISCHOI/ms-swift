#!/bin/bash
# Pre-flight on worker35030/31: a different cluster (not our NFS). What do we need to know to run the
# issue-1b reproduction here? GPU count/idle, IB devices, bootstrap NIC, container runtime, image.
echo "host=$(hostname)"
echo "=== GPU idle (mthreads-gmi, first 10 lines):"
mthreads-gmi 2>/dev/null | grep -E '^[0-9]+ ' | awk '{printf "  gpu%s %s %s\n", $1, $(NF-1), $NF}' | head -n 10
echo "  total lines: $(mthreads-gmi 2>/dev/null | grep -cE '^[0-9]+ ')"
echo "=== IB / RoCE devices:"
ls /dev/infiniband 2>/dev/null | tr '\n' ' '; echo
for d in /sys/class/infiniband/mlx5_*; do [ -d "$d" ] && echo "  $(basename $d): $(cat $d/ports/1/link_layer 2>/dev/null) $(cat $d/ports/1/state 2>/dev/null) $(cat $d/ports/1/rate 2>/dev/null)"; done | head -n 12
echo "=== NICs with IPv4 (bootstrap candidates):"
ip -4 -br addr 2>/dev/null | grep -v -E '^lo|veth|docker|cali|ibp' | awk '{print "  "$1, $3}'
echo "=== mt-peermem / kernel-mft:"
dkms status 2>/dev/null | grep -E 'mt-peermem|mtgpu' | sed 's/^/  /'
echo "=== container runtime:"
docker info 2>/dev/null | grep -E 'Runtimes|Default Runtime' | sed 's/^/  /'
echo "=== torch_musa/mccl inside the image (quick import test, no GPU):"
IMG=$(docker images --format '{{.Repository}}:{{.Tag}}' 2>/dev/null | grep -m1 'musa4.3.10-torch2.9.0.post1' | grep -v joybuilder)
echo "  image=$IMG"
timeout 60 docker run --rm --entrypoint bash "$IMG" -c 'python3 -c "import torch, torch_musa; print(\"  torch\", torch.__version__, \"mccl\", torch_musa.mccl_version() if hasattr(torch_musa,\"mccl_version\") else \"?\")" 2>&1 | tail -n 2; ls /usr/local/musa/lib/libmccl.so* 2>/dev/null | head -n 2 | sed "s/^/  /"; command -v torchrun | sed "s/^/  torchrun=/"' 2>&1 | tail -n 5
