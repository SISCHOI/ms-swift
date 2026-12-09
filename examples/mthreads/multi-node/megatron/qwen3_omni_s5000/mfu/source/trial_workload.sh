#!/bin/bash
# Was a step of the MBS-2 run the same amount of work? Check global batch, micro batch, the number
# of micro-batches the scheduler actually ran, and the packed-token count implied by the loss mask.
R=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
T="${1:?trial}"
D=$(ls -d "$R/trials/$T/project/logs/"*/ 2>/dev/null | head -n 1)
L="$D/train.node0.log"
echo "== trial.env batch fields"
grep -E "global_batch|nnodes|variant|MB_PER_RANK" "$R/trials/$T/trial.env" 2>/dev/null | head -n 6
echo "== megatron args it actually used"
grep -a -o -e "micro_batch_size [0-9]*" -e "global_batch_size [0-9]*" -e "num_layers [0-9]*" \
    -e "seq_length [0-9]*" "$L" 2>/dev/null | sort -u | head -n 8
echo "== micro-batch count / iteration summary printed by megatron"
grep -a -i -e "number of micro-batches" -e "microbatches" -e "num_microbatches" "$L" 2>/dev/null | head -n 4 | cut -c1-170
echo "== per-step MoE dispatch calls (a proxy for layers x micro-batches)"
grep -a -o "QWEN_DISP_STATS calls=[0-9]*" "$L" 2>/dev/null | tail -n 3
echo "== the step metric lines with SM/DRAM"
grep -a -o "step=[0-9]* time=[0-9.]*s SM=[0-9.]* DRAM=[0-9.]*" "$L" 2>/dev/null | tail -n 4
