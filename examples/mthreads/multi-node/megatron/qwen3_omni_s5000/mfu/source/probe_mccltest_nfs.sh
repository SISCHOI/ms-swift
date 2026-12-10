#!/bin/bash
# Inspect the mccl-test material already on the shared NFS and how it has been run here.
B=/mnt/his_test
echo "== /mnt/his_test/mccl_test"
ls -la "$B/mccl_test" 2>/dev/null | head -n 20
echo "== FlightCheck/mccl_test"
ls -la "$B/FlightCheck/mccl_test" 2>/dev/null | head -n 20
echo "== pair tester head"
sed -n '1,60p' "$B/FlightCheck/mccl_test/mccl_pair_tester.sh" 2>/dev/null | cut -c1-170
echo "== all2all tester head"
sed -n '1,40p' "$B/FlightCheck/mccl_test/mccl_all2all_tester.sh" 2>/dev/null | cut -c1-170
