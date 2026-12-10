#!/bin/bash
B=/mnt/his_test
echo "== mth_mccl_test_indocker.py (head)"
sed -n '1,70p' "$B/tutor/tests/mth_mccl_test_indocker.py" 2>/dev/null | cut -c1-170
echo "== 4node log 1 (how it was invoked)"
grep -a -m 12 -e "mpirun" -e "docker run" -e "hostfile" -e "MCCL_IB" "$B/mccl_4node_test_1.log" 2>/dev/null | cut -c1-180
echo "== tail of 4node log 1"
tail -n 12 "$B/mccl_4node_test_1.log" 2>/dev/null | cut -c1-180
