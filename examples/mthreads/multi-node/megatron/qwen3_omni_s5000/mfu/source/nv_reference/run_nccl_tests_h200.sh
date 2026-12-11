#!/bin/bash
# Launcher 2 on H200: mpirun + official nccl-tests, built with MPI=1, same shapes as the MUSA side.
# Run on node0 (231); reaches node1 via passwordless ssh (these two have it).
set -u
export PATH=/home/mccxadmin/.local/bin:/usr/local/bin:$PATH
N0=10.10.142.231; N1=10.10.142.232
SRC=/home/mccxadmin/nv_ref/nccl-tests
if [ ! -x "$SRC/build/all_reduce_perf" ] || [ ! -x "$SRC/build/sendrecv_perf" ]; then
  echo "building nccl-tests (MPI=1) ..."
  rm -rf "$SRC"; mkdir -p "$SRC"; cd "$SRC" && unzip -q -o /home/mccxadmin/nv_ref/nccl-tests.zip && cd - >/dev/null
  ( cd "$SRC" && make -j"$(nproc)" MPI=1 MPI_HOME=/usr/lib/x86_64-linux-gnu/openmpi \
      CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}" NCCL_HOME=/usr/local ) > "$SRC/build.log" 2>&1 || { echo "BUILD FAILED"; grep -a -m 5 -e "error" -e "Error" "$SRC/build.log" | cut -c1-200; exit 4; }
  echo "built: $(ls $SRC/build/*_perf | wc -l) binaries"
fi
# nccl-tests must see the same NCCL on both nodes: ship the 2.28.9 copy path via -x LD_PRELOAD
PIN=/home/mccxadmin/nccl_2289/libnccl.so.2
scp -q "$PIN" "$N1:/home/mccxadmin/nccl_2289/libnccl.so.2" 2>/dev/null || { ssh "$N1" "mkdir -p /home/mccxadmin/nccl_2289"; scp -q "$PIN" "$N1:/home/mccxadmin/nccl_2289/libnccl.so.2"; }
COMMON=(-x NCCL_DEBUG=INFO -x NCCL_DEBUG_SUBSYS=INIT,NET -x NCCL_SOCKET_IFNAME=bond0
        -x NCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_2,mlx5_5,mlx5_6,mlx5_7 -x PATH -x LD_PRELOAD="$PIN")
for np in 16 2; do
  per=8; [ "$np" = 2 ] && per=1
  for prog in all_reduce sendrecv; do
    echo "=== mpirun $prog np=$np ($per/node)"
    timeout 300 mpirun --allow-run-as-root -host "$N0:$per,$N1:$per" -np $np --map-by ppr:$per:node \
      --mca btl_tcp_if_include bond0 "${COMMON[@]}" "$SRC/build/${prog}_perf" -b 8M -e 512M -f 2 -g 1 2>&1 \
      | grep -a -E '^ +(8388608|33554432|536870912) +[0-9]+ +float|Avg bus|NET/IB : Using|NCCL version|ERROR|WARN' \
      | sed 's/^.*NCCL INFO //' | sort | uniq -c | sort -rn | head -n 6 | cut -c1-200
  done
done
