#!/bin/bash
# Stand up one long-lived, ssh-reachable container per node for multi-node mccl-test.
# usage: bash setup_mccl_container.sh <node_index 0|1>
set -u
NODE="${1:?node index}"
NAME=mccl_p2p
IMG=dockerhub.kubekey.local/his-test/training-suite:v2.2.0
HOSTNAME_SUFFIX=$((16 + NODE))

echo "== existing container?"
docker rm -f "$NAME" >/dev/null 2>&1

echo "== start container"
docker run -d --name "$NAME" \
  --runtime=mthreads --network=host --ipc=host --shm-size=32g \
  --ulimit memlock=-1 --ulimit nofile=65536 --pids-limit 65536 \
  --device=/dev/infiniband:/dev/infiniband \
  --hostname "mcclnode${HOSTNAME_SUFFIX}" \
  -v /mnt/his_test:/mnt/his_test \
  --entrypoint bash "$IMG" -c "sleep 100000" >/dev/null
echo "started: $(docker ps --format '{{.Names}}' | grep -x "$NAME" || echo MISSING)"

echo "== sshd inside image?"
docker exec "$NAME" bash -c 'which sshd /usr/sbin/sshd 2>/dev/null; command -v ssh; ls /usr/local/openmpi/bin/mpirun; ls /usr/local/musa/mccl_test 2>/dev/null | head -n 4' 2>&1 | head -n 12

echo "== hostname inside"
docker exec "$NAME" hostname
