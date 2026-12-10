#!/bin/bash
# Locate where the 16-rank single group stalls on 3.3.8: run each size separately under a timeout.
export PATH=/usr/local/openmpi/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/musa/lib:/usr/local/musa/mudnn/lib:/usr/local/openmpi/lib:${LD_LIBRARY_PATH:-}
MC=/usr/local/musa/mccl_test
LOG=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/collect/mccl_p2p_338
cat > /root/hostfile_mccl <<EOF
10.121.33.21 slots=8
10.121.33.23 slots=8
EOF
BASE=(-x MCCL_PROTOS=2 -x MCCL_ALGOS=1 -x MCCL_BUFFSIZE=41943040 -x MCCL_IB_GID_INDEX=3
      -x MCCL_CROSS_NIC=1 -x MUSA_USERQ=1 -x MCCL_NET_SHARED_BUFFERS=0 -x PATH -x LD_LIBRARY_PATH)
for size in 8M 16M 32M 64M 128M 256M 512M; do
  timeout 180 mpirun --allow-run-as-root -hostfile /root/hostfile_mccl -np 16 \
    --mca plm_rsh_args "-p 2222" --mca btl_tcp_if_include bond0 --map-by ppr:8:node \
    "${BASE[@]}" stdbuf -oL -eL "$MC/sendrecv_perf" -b $size -e $size -f 2 -g 1 \
    > "$LOG/A_size_${size}.log" 2>&1
  rc=$?
  row=$(grep -a -E "^ +[0-9]+ +[0-9]+ +float" "$LOG/A_size_${size}.log" | tail -n 1 | awk '{print $1" B: "$6" us, "$7" GB/s"}')
  echo "size=$size rc=$rc ${row:+[$row]}"
  if [ $rc -ne 0 ]; then
    docker exec mccl_p2p bash -c "pkill -9 -f sendrecv_perf; pkill -9 -f mpirun" 2>/dev/null
    sleep 3
  fi
done
