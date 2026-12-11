#!/bin/bash
# Is the allreduce check itself wrong, or does MCCL return a wrong value? Single node, 2 ranks, no IB.
docker exec mccl_la bash -c '
cat > /tmp/ar2.py <<"EOF"
import os, torch, torch_musa, torch.distributed as dist
torch.musa.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("mccl")
r=int(os.environ["RANK"]); w=int(os.environ["WORLD_SIZE"])
for dt in (torch.float32, torch.bfloat16):
    x=torch.ones(1<<19, dtype=dt, device="musa")*(r+1)
    dist.all_reduce(x); torch.musa.synchronize()
    exp=float(sum(range(1,w+1)))
    if r==0: print(f"AR dtype={dt} world={w} expected={exp} got={x[0].item()} ok={bool(torch.all(x==exp).item())}", flush=True)
dist.destroy_process_group()
EOF
cd /tmp && timeout 120 torchrun --nnodes 1 --node_rank 0 --nproc_per_node 2 --master_port 29981 ar2.py 2>&1 | grep -a AR'
docker exec mccl_la pkill -9 -f ar2.py 2>/dev/null
