#!/bin/bash
# Decide where mccl-test can run: host MUSA install? mpirun? ssh identity we hold?
echo "== whoami=$(whoami) home=$HOME"
echo "== host MUSA"
ls -d /usr/local/musa /usr/local/musa/lib /usr/local/musa/mccl_test 2>/dev/null
ls /usr/local/musa/lib/libmusa.so* 2>/dev/null | head -n 2
echo "== mccl library"
ls /usr/local/musa/lib/libmccl* /usr/lib/libmccl* /usr/local/lib/libmccl* 2>/dev/null | head -n 4
echo "== mpirun on host"
which mpirun mpicc 2>/dev/null; ls -d /usr/local/openmpi 2>/dev/null
echo "== do the NFS p2p binaries resolve their libs on the host?"
ldd /mnt/his_test/mccl_test/p2pBandwidthLatencyTest 2>&1 | grep -e "not found" -e "mccl" -e "musa" | head -n 8
echo "== ssh keys present for this user"
ls -la ~/.ssh 2>/dev/null | head -n 8
echo "== hostname resolution between the two nodes"
getent hosts 10.121.32.17 2>/dev/null; hostname -f 2>/dev/null
