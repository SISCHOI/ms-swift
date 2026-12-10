#!/bin/bash
# Degradation matrix, V1: the same pair without /dev/infiniband in the container.
export PATH=/usr/local/openmpi/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/musa/lib:/usr/local/musa/mudnn/lib:/usr/local/openmpi/lib:${LD_LIBRARY_PATH:-}
MC=/usr/local/musa/mccl_test
LOG=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/collect/mccl_degrade
mkdir -p "$LOG"
echo -n "infiniband_devices_visible="; ls /dev/infiniband 2>/dev/null | wc -l
timeout 240 mpirun --allow-run-as-root --host 10.121.32.16:1,10.121.32.17:1 -np 2 \
  --map-by ppr:1:node --oversubscribe \
  --mca plm_rsh_args "-p 2223" --mca btl_tcp_if_include bond0 \
  -x MCCL_PROTOS=2 -x MCCL_ALGOS=1 -x MCCL_BUFFSIZE=41943040 -x MCCL_IB_GID_INDEX=3 \
  -x MCCL_CROSS_NIC=1 -x MUSA_USERQ=1 -x MCCL_NET_SHARED_BUFFERS=0 -x PATH -x LD_LIBRARY_PATH \
  -x MUSA_VISIBLE_DEVICES=0 -x MTHREADS_VISIBLE_DEVICES=0 \
  -x MCCL_DEBUG=INFO -x MCCL_DEBUG_SUBSYS=INIT,NET \
  "$MC/sendrecv_perf" -b 32M -e 32M -f 2 -g 1 > "$LOG/V1_no_ib_device.log" 2>&1
rc=$?
ib=$(grep -a -c "NET/IB" "$LOG/V1_no_ib_device.log" 2>/dev/null || echo 0)
sock=$(grep -a -c "NET/Socket" "$LOG/V1_no_ib_device.log" 2>/dev/null || echo 0)
row=$(grep -a -E "^ *33554432 +[0-9]+ +float" "$LOG/V1_no_ib_device.log" | tail -n 1 | awk '{print $6" us, "$7" GB/s"}')
err=$(grep -a -m 1 -i -e "error" -e "fail" -e "invalid" -e "not permitted" "$LOG/V1_no_ib_device.log" | cut -c1-110)
printf "%-26s rc=%-3s ib=%-3s socket=%-3s %s%s\n" "V1_no_ib_device" "$rc" "$ib" "$sock" "${row:+[$row] }" "${ERR:+}${err:+ERR: $err}"
echo "logs: $LOG"
