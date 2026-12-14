#!/bin/bash
# Print the image's libmccl.so.2 md5 + size so the two clusters can be compared byte-for-byte.
IMG=$(docker images --format '{{.Repository}}:{{.Tag}}' | grep -m1 "$1")
echo "host=$(hostname) image=$IMG"
docker run --rm --entrypoint bash "$IMG" -c 'md5sum /usr/local/musa/lib/libmccl.so.2; stat -c "size=%s" /usr/local/musa/lib/libmccl.so.2; readlink -f /usr/local/musa/lib/libmccl.so.2' 2>&1 | tail -n 3
