#!/bin/bash
# Is the garbage collector already off during training in this stack? (If yes, gc.freeze() adds nothing.)
F=/usr/local/lib/python3.12/site-packages/swift/megatron/callbacks/default_flow.py
echo "== default_flow.py around the gc call"
sed -n '1,40p' "$F" | cut -c1-160
echo "== every gc call in swift/megatron"
grep -rn "gc\.\(disable\|enable\|freeze\|collect\)" /usr/local/lib/python3.12/site-packages/swift/megatron 2>/dev/null | head -n 12 | cut -c1-170
echo "== does the trainer loop call it per step?"
grep -rn "default_flow\|DefaultFlow\|on_step_start\|on_train_begin" /usr/local/lib/python3.12/site-packages/swift/megatron/trainers/base.py 2>/dev/null | head -n 6 | cut -c1-170
echo "== r297 trial scripts present?"
ls -d /mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/trials/r297_tokloss_final/project/scripts 2>&1
ls /mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/trials/r297_tokloss_final/ 2>&1 | head -n 8
