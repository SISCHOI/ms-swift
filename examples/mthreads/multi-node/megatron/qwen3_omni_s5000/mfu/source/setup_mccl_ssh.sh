#!/bin/bash
# Bring up sshd on port 2222 inside the mccl_p2p container and prepare key auth.
# usage: bash setup_mccl_ssh.sh <role: head|peer> [head_pubkey]
set -u
ROLE="${1:?role}"
HEAD_PUB="${2:-}"
NAME=mccl_p2p

docker exec "$NAME" bash -c '
set -e
mkdir -p /root/.ssh /run/sshd
chmod 700 /root/.ssh
touch /root/.ssh/authorized_keys
chmod 600 /root/.ssh/authorized_keys
ssh-keygen -A >/dev/null 2>&1 || true
# Dedicated sshd on 2222 so it does not collide with the host sshd on 22.
cat > /etc/ssh/sshd_config.mccl <<EOF
Port 2222
PermitRootLogin yes
PubkeyAuthentication yes
PasswordAuthentication no
AuthorizedKeysFile /root/.ssh/authorized_keys
HostKey /etc/ssh/ssh_host_ed25519_key
HostKey /etc/ssh/ssh_host_rsa_key
UsePAM no
Subsystem sftp /usr/lib/openssh/sftp-server
EOF
pkill -f "sshd -f /etc/ssh/sshd_config.mccl" 2>/dev/null || true
/usr/sbin/sshd -f /etc/ssh/sshd_config.mccl
sleep 1
(ss -ltnp 2>/dev/null || netstat -ltnp 2>/dev/null) | grep 2222 || echo "PORT_CHECK_FAILED"
' 2>&1 | tail -n 4

if [[ "$ROLE" == head ]]; then
    docker exec "$NAME" bash -c '
    [ -f /root/.ssh/id_ed25519 ] || ssh-keygen -t ed25519 -N "" -f /root/.ssh/id_ed25519 >/dev/null
    cat /root/.ssh/id_ed25519.pub
    # accept our own key for the self hop mpirun needs
    grep -qxF "$(cat /root/.ssh/id_ed25519.pub)" /root/.ssh/authorized_keys || \
        cat /root/.ssh/id_ed25519.pub >> /root/.ssh/authorized_keys
    ' 2>&1 | tail -n 2
else
    if [[ -n "$HEAD_PUB" ]]; then
        docker exec "$NAME" bash -c "grep -qxF '$HEAD_PUB' /root/.ssh/authorized_keys || echo '$HEAD_PUB' >> /root/.ssh/authorized_keys; wc -l < /root/.ssh/authorized_keys"
    fi
fi
