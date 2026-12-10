#!/bin/bash
# Timing pass for the degradation matrix: same variants, MCCL debug off so the perf table stays clean.
export PATH=/usr/local/openmpi/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/musa/lib:/usr/local/musa/mudnn/lib:/usr/local/openmpi/lib:${LD_LIBRARY_PATH:-}
MC=/usr/local/musa/mccl_test
LOG=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/collect/mccl_degrade
mkdir -p "$LOG"
N0=10.121.32.16; N1=10.121.32.17
BASE=(-x MCCL_PROTOS=2 -x MCCL_ALGOS=1 -x MCCL_BUFFSIZE=41943040 -x MCCL_IB_GID_INDEX=3
      -x MCCL_CROSS_NIC=1 -x MUSA_USERQ=1 -x MCCL_NET_SHARED_BUFFERS=0 -x PATH -x LD_LIBRARY_PATH)

run_timing() {
  local tag="$1"; shift
  local log="$LOG/T_${tag}.log"
  timeout 300 mpirun --allow-run-as-root --host $N0:1,$N1:1 -np 2 \
    --map-by ppr:1:node --oversubscribe \
    --mca plm_rsh_args "-p 2222" --mca btl_tcp_if_include bond0 \
    "${BASE[@]}" -x MUSA_VISIBLE_DEVICES=0 -x MTHREADS_VISIBLE_DEVICES=0 "$@" \
    "$MC/sendrecv_perf" -b 32M -e 32M -f 2 -g 1 > "$log" 2>&1
  local rc=$?
  local row=$(grep -a -E "^ *33554432 " "$log" | grep -a -v mcclnode | tail -n 1 | awk '{print $6" us, "$7" GB/s"}')
  local err=$(grep -a -m 1 -i -e "error" -e "fail" "$log" | cut -c1-100)
  printf "%-24s rc=%-3s %s %s\n" "$tag" "$rc" "${row:+[$row]}" "${err:+ERR: $err}"
  docker exec mccl_p2p bash -c "pkill -9 -f sendrecv_perf; pkill -9 -f mpirun" 2>/dev/null
  sleep 2
}

echo "== timing matrix (2-rank pair, 32 MiB, no MCCL debug)"
run_timing "V0_baseline"
run_timing "V2_ib_disable" -x MCCL_IB_DISABLE=1
run_timing "V4_gid_index_0" -x MCCL_IB_GID_INDEX=0
run_timing "V5_wrong_hca" -x MCCL_IB_HCA=mlx5_99:1
run_timing "V6_no_protos" -x MCCL_PROTOS=
echo "logs: $LOG"
