#!/bin/bash
# Why allreduce_ok=false? Reproduce the check offline: allreduce of (rank+1) over 16 ranks in fp32.
export PATH=/home/mccxadmin/.local/bin:/usr/local/bin:$PATH
cat > /tmp/nv_ar.py <<'EOF'
import os, torch, torch.distributed as dist
torch.cuda.set_device(int(os.environ["LOCAL_RANK"])); dist.init_process_group("nccl")
w = int(os.environ["WORLD_SIZE"]); r = int(os.environ["RANK"])
x = torch.ones(1 << 19, dtype=torch.float32, device="cuda") * (r + 1)
for _ in range(3): dist.all_reduce(x); torch.cuda.synchronize()
exp = float(sum(range(1, w + 1)))
ok = bool(torch.all(x == exp).item())
if r == 0: print(f"AR_CHECK world={w} expected={exp} got={x[0].item()} ok={ok}", flush=True)
dist.destroy_process_group()
EOF
timeout 120 torchrun --nnodes 1 --node_rank 0 --nproc_per_node 8 --master_port 29921 /tmp/nv_ar.py 2>&1 | grep -a AR_CHECK
