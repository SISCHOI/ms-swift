#!/bin/bash
# Does the sysfs route give each visible device the CPU list of its real NUMA node?
R=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
for d in 0 3 4 7; do
    docker run --rm --runtime=mthreads --network=host -e MTHREADS_VISIBLE_DEVICES="$d" \
        --entrypoint bash -v "$R:/repro" dockerhub.kubekey.local/his-test/training-suite:v2.2.0 \
        -c "cd /repro/source && python3 -c \"import qwen_numa_pin as q; print('dev', q._current_device_index(), q._affinity_for_device(q._current_device_index())[1])\"" 2>&1 \
        | grep -e dev -e Error | head -n 2
done
