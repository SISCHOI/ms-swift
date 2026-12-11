#!/bin/bash
# On 232: bring in 231's system libnccl 2.28.9 (user dir only, no system change) so both nodes match.
# Reads the .so from stdin (piped over ssh from 231), so no shared mount is needed.
set -eu
D=/home/mccxadmin/nccl_2289; mkdir -p "$D"
cat > "$D/libnccl.so.2"
chmod 755 "$D/libnccl.so.2"
echo "saved $(stat -c %s "$D/libnccl.so.2") bytes to $D/libnccl.so.2"
python3 - "$D/libnccl.so.2" <<'PY'
import sys, ctypes
l = ctypes.CDLL(sys.argv[1]); l.ncclGetVersion.restype = ctypes.c_int
v = l.ncclGetVersion(); print(f"version: {v//10000}.{(v//100)%100}.{v%100}")
PY
