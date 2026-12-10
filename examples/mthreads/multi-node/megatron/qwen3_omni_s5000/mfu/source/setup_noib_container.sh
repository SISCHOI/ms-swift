#!/bin/bash
# Start a second container WITHOUT /dev/infiniband, sshd on 2223, to reproduce the Socket fallback.
# usage: bash setup_noib_container.sh <node_index 0|1>
set -u
role="${2:-}"
pubkey="${3:-}"
NODE="${1:?node index}"
NAME=mccl_noib
IMG=dockerhub.kubekey.local/his-test/training-suite:v2.2.0
docker rm -f "$NAME" >/dev/null 2>&1
docker run -d --name "$NAME" \
  --runtime=mthreads --network=host --ipc=host --shm-size=32g \
  --ulimit memlock=-1 --ulimit nofile=65536 --pids-limit 65536 \
  --hostname "noibnode$((16 + NODE))" \
  -v /mnt/his_test:/mnt/his_test \
  --entrypoint bash "$IMG" -c "sleep 100000" >/dev/null
echo "started: $(docker ps --format '{{.Names}}' | grep -x "$NAME" || echo MISSING)"

docker exec "$NAME" bash -c '
set -e
echo -n "infiniband_devices="; ls /dev/infiniband 2>/dev/null | wc -l
mkdir -p /root/.ssh /run/sshd; chmod 700 /root/.ssh; touch /root/.ssh/authorized_keys; chmod 600 /root/.ssh/authorized_keys
ssh-keygen -A >/dev/null 2>&1 || true
cat > /etc/ssh/sshd_config.mccl2 <<EOF
Port 2223
PermitRootLogin yes
PubkeyAuthentication yes
PasswordAuthentication no
AuthorizedKeysFile /root/.ssh/authorized_keys
HostKey /etc/ssh/ssh_host_ed25519_key
HostKey /etc/ssh/ssh_host_rsa_key
UsePAM no
EOF
pkill -f "sshd -f /etc/ssh/sshd_config.mccl2" 2>/dev/null || true
' 2>&1 | tail -n 2
docker exec -d "$NAME" /usr/sbin/sshd -f /etc/ssh/sshd_config.mccl2 2>/dev/null
sleep 2
docker exec "$NAME" bash -c '(ss -ltn 2>/dev/null || netstat -ltn) | grep -c 2223'
if [[ "$role" == head && -n "$pubkey" ]]; then
    docker exec "$NAME" bash -c "grep -qxF '$3' /root/.ssh/authorized_keys || echo '$3' >> /root/.ssh/authorized_keys; wc -l < /root/.ssh/authorized_keys"
fi
if [[ "$role" == genkey ]]; then
    docker exec "$NAME" bash -c 'ls /root/.ssh/id_ed25519 >/dev/null 2>&1 || ssh-keygen -t ed25519 -N "" -f /root/.ssh/id_ed25519 >/dev/null; cat /root/.ssh/id_ed25519.pub' 2>&1 | tail -n 1
fi
