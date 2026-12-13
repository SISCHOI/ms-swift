#!/bin/bash
R=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
echo "== what is flamboyant_tu"
docker inspect flamboyant_tu --format '{{.Config.Image}} | {{.Config.Cmd}} | {{range .Config.Env}}{{if or (hasPrefix . "MCCL") (hasPrefix . "RANK")}}{{.}} {{end}}{{end}}' 2>/dev/null | cut -c1-300
docker inspect flamboyant_tu --format '{{.Path}} {{.Args}}' 2>/dev/null | cut -c1-300
echo "== is it ours (torchrun/probe)?"
docker exec flamboyant_tu bash -c "ps -eo pid,etime,cmd | grep -E 'torchrun|probe_mccl|sendrecv' | grep -v grep | head -4" 2>/dev/null | cut -c1-160
echo "== node1 state"
ssh -o BatchMode=yes -o StrictHostKeyChecking=no 10.121.32.17 "docker ps --format '{{.Names}} {{.Status}}' | grep -v k8s_; mthreads-gmi | grep -c -v '0MiB(81920MiB)'; cat /tmp/launch_dc_A.log 2>/dev/null | tail -n 4" 2>/dev/null | cut -c1-160
echo "== A shape node0 log: what happened before timeout"
f="$R/collect/probe_mccl32_dc_A_p8/node0.log"
grep -a -h -e 'Using network' -e 'NET/IB' -e 'MCCL WARN' -e 'mcclCommInitRank' -e 'Connected' "$f" | sed 's/^.*MCCL INFO //' | sort | uniq -c | sort -rn | head -8 | cut -c1-170
echo "== last 8 lines of A node0"
tail -n 8 "$f" | cut -c1-170
