#!/bin/bash
# Same probe, but inside a container launched exactly like the training one (--ulimit memlock=-1),
# to separate "the buffer cannot be locked" from "the buffer is mapped write-combined".
R=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
docker run --rm --runtime=mthreads --network=host --ulimit memlock=-1 \
  -e MTHREADS_VISIBLE_DEVICES=0 -e MUSA_VISIBLE_DEVICES=0 \
  --entrypoint bash -v "$R":/repro dockerhub.kubekey.local/his-test/training-suite:v2.2.0 \
  -c 'echo "ulimit -l = $(ulimit -l)"; cd /repro/source && python3 probe_pinned_map.py' 2>&1 \
  | grep -e "ulimit -l" -e driver -e "CPU read" -e "CPU write" -e mlock -e is_pinned -e Traceback -e Error
