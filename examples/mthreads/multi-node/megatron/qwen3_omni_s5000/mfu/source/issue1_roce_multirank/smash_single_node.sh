#!/bin/bash
# Can the stack smash be reproduced on ONE machine? Single node, N ranks, RoCE (mlx5_4:1 on bond0),
# torchrun, same env as the cross-machine case. Sweep N and record: smash count, MCCL last lines.
#   bash smash_single_node.sh <N>
set -u
N=${1:-8}
export PATH=/usr/local/openmpi/bin:$PATH
export MCCL_SOCKET_IFNAME=bond0 MCCL_IB_HCA=mlx5_4:1 MCCL_IB_GID_INDEX=3 MCCL_IB_ROCE_VERSION_NUM=2
export MCCL_DEBUG=INFO MCCL_DEBUG_SUBSYS=INIT,NET
export MCCL_PROTOS=2 MCCL_ALGOS=1 MCCL_BUFFSIZE=41943040 MCCL_CROSS_NIC=1 MUSA_USERQ=1 MCCL_NET_SHARED_BUFFERS=0
cd /repro/three_issues/issue1_roce_multirank
cat > /tmp/probe_smash.py <<'EOF'
import os, torch, torch_musa, torch.distributed as dist
from datetime import timedelta
torch.musa.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("mccl", timeout=timedelta(seconds=120))
x = torch.ones(1 << 19, dtype=torch.float32, device="musa") * (dist.get_rank() + 1)
dist.all_reduce(x); torch.musa.synchronize()
print(f"RANK {dist.get_rank()} allreduce ok={bool(torch.all(x == dist.get_world_size() * (dist.get_world_size() + 1) / 2).item())}", flush=True)
dist.destroy_process_group()
EOF
OUT=/tmp/smash_single_${N}
timeout 300 torchrun --nnodes 1 --node_rank 0 --nproc_per_node "$N" --master_port 29851 /tmp/probe_smash.py > "$OUT.log" 2>&1
rc=$?
smash=$(grep -a -c "stack smashing" "$OUT.log"); ok=$(grep -a -c "allreduce ok=True" "$OUT.log")
catchn=$(grep -a -c "CATCH_SMASH" "$OUT.log")
echo "N=$N rc=$rc smash=$smash allreduce_ok=$ok catch=$catchn"
grep -a "CATCH_SMASH" "$OUT.log" | head -n 3
grep -a -e "NET/IB : Using" -e "Using network" -e "Init COMPLETE" -e "MCCL WARN" -e "MCCL ERROR" "$OUT.log" | sed 's/^.*MCCL //' | sort | uniq -c | sort -rn | head -n 8 | cut -c1-170
