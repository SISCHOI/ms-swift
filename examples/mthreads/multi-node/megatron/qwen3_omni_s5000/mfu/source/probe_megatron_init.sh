#!/bin/bash
# Is the MUSA adaptor (which patches torch.cuda -> MUSA) enabled by the training scripts, and how?
T=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/trials/r265_pp2_deepgemm/project/scripts
echo "== run script"
grep -n -e adaptor -e TITAN -e PYTHONPATH -e USE_MUSA "$T/run_train_megatron.sh" 2>/dev/null | head -n 10 | cut -c1-200
echo "== sft_main"
grep -n -e adaptor -e titan "$T/sft_main.py" 2>/dev/null | head -n 10 | cut -c1-200
echo "== torch.cuda.set_device behaviour inside the image, plain"
docker run --rm --runtime=mthreads -e MTHREADS_VISIBLE_DEVICES=0 --entrypoint bash \
    dockerhub.kubekey.local/his-test/training-suite:v2.2.0 -c '
python3 - <<PY 2>&1 | tail -n 6
import torch, torch_musa
print("device_count:", torch.cuda.device_count(), "| musa count:", torch.musa.device_count())
try:
    torch.cuda.set_device(0); print("torch.cuda.set_device(0) ok")
except Exception as e:
    print("torch.cuda.set_device(0) fails:", repr(e)[:90])
try:
    import training_musa_adaptor as a
    print("adaptor:", a.__file__)
except Exception as e:
    print("adaptor import:", repr(e)[:90])
PY'
echo "== site .pth files that could auto-import an adaptor"
docker run --rm --runtime=mthreads --entrypoint bash dockerhub.kubekey.local/his-test/training-suite:v2.2.0 -c \
    'ls /usr/local/lib/python3.12/site-packages/*.pth 2>/dev/null; cat /usr/local/lib/python3.12/site-packages/*.pth 2>/dev/null | sort -u | head -n 12'
