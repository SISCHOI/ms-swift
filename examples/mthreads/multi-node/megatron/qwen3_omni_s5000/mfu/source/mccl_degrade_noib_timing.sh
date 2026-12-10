#!/bin/bash
# Clean timing for V1 (no /dev/infiniband visible), MCCL debug off.
export PATH=/usr/local/openmpi/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/musa/lib:/usr/local/musa/mudnn/lib:/usr/local/openmpi/lib:${LD_LIBRARY_PATH:-}
MC=/usr/local/musa/mccl_test
LOG=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/collect/mccl_degrade
mkdir -p "$LOG"
echo -n "infiniband_devices_visible="; ls /dev/infiniband 2>/dev/null | wc -l
timeout 300 mpirun --allow-run-as-root --host 10.121.32.16:1,10.121.32.17:1 -np 2 \
  --map-by ppr:1:node --oversubscribe \
  --mca plm_rsh_args "-p 2223" --mca btl_tcp_if_include bond0 \
  -x MCCL_PROTOS=2 -x MCCL_ALGOS=1 -x MCCL_BUFFSIZE=41943040 -x MCCL_IB_GID_INDEX=3 \
  -x MCCL_CROSS_NIC=1 -x MUSA_USERQ=1 -x MCCL_NET_SHARED_BUFFERS=0 -x PATH -x LD_LIBRARY_PATH \
  -x MUSA_VISIBLE_DEVICES=0 -x MTHREADS_VISIBLE_DEVICES=0 \
  "$MC/sendrecv_perf" -b 32M -e 32M -f 2 -g 1 > "$LOG/T_V1_no_ib_device.log" 2>&1
rc=$?
row=$(grep -a -E "^ *33554432 " "$LOG/T_V1_no_ib_device.log" | grep -a -v mcclnode | tail -n 1 | awk '{print $6" us, "$7" GB/s"}')
printf "V1_no_ib_device rc=%s %s\n" "$rc" "${row:+[$row]}"
docker exec mccl_noib bash -c "pkill -9 -f sendrecv_perf; pkill -9 -f mpirun" 2>/dev/null
