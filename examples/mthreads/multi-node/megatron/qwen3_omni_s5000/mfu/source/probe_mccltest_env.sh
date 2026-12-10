#!/bin/bash
# Probe host 10.121.32.16/.17 for mccl-test availability and test readiness.
echo "== host $(hostname -s) date=$(date +%T)"
echo "== GPUs"
mthreads-gmi 2>/dev/null | grep -E "^[0-9]+\s" | head -n 9 || echo "mthreads-gmi unavailable"
echo "== containers (ours vs all)"
docker ps --format '{{.Names}}' 2>/dev/null | head -n 6
echo "total_running=$(docker ps -q 2>/dev/null | wc -l)"
echo "== mccl-test on host"
ls -d /home/mccxadmin/mccl* /opt/mccl* /root/mccl* 2>/dev/null | head -n 10
find /mnt/his_test -maxdepth 4 -iname "*mccl*test*" -o -maxdepth 4 -iname "mccl-test*" 2>/dev/null | head -n 10
echo "== shared mounts"
df -h 2>/dev/null | grep -E "nfs|his_test|192\.168|10\.121" | head -n 5
echo "== openmpi"
ls -d /usr/local/openmpi/bin 2>/dev/null; which mpirun 2>/dev/null
echo "== ssh between nodes (container-level not needed if mpirun over host works)"
echo "== rdma devices"
ls /dev/infiniband 2>/dev/null | head -n 5
