#!/bin/bash
# What does S5000_PROFILE switch on, and where does the trace land?
R=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
echo "== S5000_PROFILE references"
grep -rn "S5000_PROFILE" "$R/source" 2>/dev/null | head -n 8 | cut -c1-180
echo "== profiler call sites"
grep -rn -e "torch.profiler" -e "profile(" -e "export_chrome_trace" "$R/source" 2>/dev/null | head -n 10 | cut -c1-180
echo "== is a profiler helper shipped?"
ls "$R/source" | grep -i -e prof -e trace | head -n 8
