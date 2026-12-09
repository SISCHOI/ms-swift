#!/bin/bash
# The interface the current TCP transport implements, so the RoCE variant can replace the same seam.
R=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
F=$R/source/qwen_tcp_p2p.py
echo "== public functions"
grep -n "^def \|^class " "$F" | head -n 30 | cut -c1-150
echo "== what install() patches"
grep -n -A24 "^def install" "$F" | head -n 34 | cut -c1-160
echo "== signatures of send/recv entry points"
grep -n -B2 -A6 "^def tcp_isend\|^def tcp_irecv\|^def tcp_send\|^def tcp_recv" "$F" | head -n 60 | cut -c1-160
