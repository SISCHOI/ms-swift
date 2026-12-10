#!/bin/bash
# Degradation matrix: which missing precondition makes MCCL fall back to NET/Socket?
# Runs one 2-rank pair (GPU0) on 10.121.32.16 <-> 10.121.32.17 inside the /dev/infiniband container.
export PATH=/usr/local/openmpi/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/musa/lib:/usr/local/musa/mudnn/lib:/usr/local/openmpi/lib:${LD_LIBRARY_PATH:-}
MC=/usr/local/musa/mccl_test
LOG=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/collect/mccl_degrade
mkdir -p "$LOG"
N0=10.121.32.16; N1=10.121.32.17
BASE=(-x MCCL_PROTOS=2 -x MCCL_ALGOS=1 -x MCCL_BUFFSIZE=41943040 -x MCCL_IB_GID_INDEX=3
      -x MCCL_CROSS_NIC=1 -x MUSA_USERQ=1 -x MCCL_NET_SHARED_BUFFERS=0 -x PATH -x LD_LIBRARY_PATH)

run_variant() {
  local tag="$1"; shift
  local port="${1:-2222}"; shift
  local log="$LOG/V_${tag}.log"
  timeout 240 mpirun --allow-run-as-root --host $N0:1,$N1:1 -np 2 \
    --map-by ppr:1:node --oversubscribe \
    --mca plm_rsh_args "-p $port" --mca btl_tcp_if_include bond0 \
    "${BASE[@]}" -x MUSA_VISIBLE_DEVICES=0 -x MTHREADS_VISIBLE_DEVICES=0 \
    -x MCCL_DEBUG=INFO -x MCCL_DEBUG_SUBSYS=INIT,NET "$@" \
    "$MC/sendrecv_perf" -b 32M -e 32M -f 2 -g 1 > "$log" 2>&1
  local rc=$?
  local ib=$(grep -a -c "NET/IB" "$log" 2>/dev/null || echo 0)
  local sock=$(grep -a -c "NET/Socket" "$log" 2>/dev/null || echo 0)
  local row=$(grep -a -E "^ *33554432 +[0-9]+ +float" "$log" | tail -n 1 | awk '{print $6" us, "$7" GB/s"}')
  local err=$(grep -a -m 1 -i -e "error" -e "fail" -e "invalid" -e "not permitted" "$log" | cut -c1-110)
  printf "%-26s rc=%-3s ib=%-3s socket=%-3s %s%s\n" "$tag" "$rc" "$ib" "$sock" "${row:+[$row] }" "${err:+ERR: $err}"
  docker exec mccl_p2p bash -c "pkill -9 -f sendrecv_perf; pkill -9 -f mpirun" 2>/dev/null
  sleep 2
}

echo "== variant matrix (2-rank pair, 32 MiB, 3.3.10 nodes)"
run_variant "V0_baseline"
run_variant "V2_ib_disable" 2222 -x MCCL_IB_DISABLE=1
run_variant "V4_gid_index_0" 2222 -x MCCL_IB_GID_INDEX=0
run_variant "V5_wrong_hca" 2222 -x MCCL_IB_HCA=mlx5_99:1
run_variant "V6_no_protos" 2222 -x MCCL_PROTOS=
run_variant "V7_wrong_bootstrap_nic" 2222 -x MCCL_SOCKET_IFNAME=eth9
echo "logs: $LOG"
