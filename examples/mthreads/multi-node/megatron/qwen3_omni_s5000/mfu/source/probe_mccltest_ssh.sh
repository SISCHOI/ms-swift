#!/bin/bash
# Can node0 reach node1 without a password, and are the mccl-test binaries runnable in the container?
echo "== ssh .16 -> .17 (host level, no password expected?)"
timeout 15 ssh -o BatchMode=yes -o StrictHostKeyChecking=no 10.121.32.17 hostname 2>&1 | head -n 3
echo "rc=$?"
echo "== ssh .16 -> .17 as mccxadmin"
timeout 15 ssh -o BatchMode=yes -o StrictHostKeyChecking=no mccxadmin@10.121.32.17 hostname 2>&1 | head -n 3
echo "== mccl-test binaries on NFS"
ls -la /mnt/his_test/mccl_test/sendrecv_perf /mnt/his_test/mccl_test/p2pBandwidthLatencyTest 2>/dev/null
echo "== container image present?"
docker images --format '{{.Repository}}:{{.Tag}}' 2>/dev/null | grep -i -e training-suite -e mccl 2>/dev/null | head -n 5
echo "== same binaries inside the training image?"
docker run --rm --runtime=mthreads --entrypoint bash dockerhub.kubekey.local/his-test/training-suite:v2.2.0 -c 'ls -la /usr/local/musa/mccl_test/ 2>/dev/null | head -n 8; echo "---"; ls /usr/local/openmpi/bin/mpirun 2>/dev/null || echo "no openmpi in image"' 2>&1 | head -n 14
