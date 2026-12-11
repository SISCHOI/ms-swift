#!/bin/bash
# Is torchrun itself healthy on this host? Step by step, no remote, no NCCL.
export PATH=/home/mccxadmin/.local/bin:/usr/local/bin:$PATH
echo "host=$(hostname)"
echo "which torchrun: $(command -v torchrun)"
echo "head: $(head -n1 "$(command -v torchrun)" 2>/dev/null)"
echo "--- torchrun --version (10s timeout):"
timeout 10 torchrun --version 2>&1 | tail -n 2; echo "rc=$?"
echo "--- python import torch (20s timeout):"
timeout 20 python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" 2>&1 | tail -n 2; echo "rc=$?"
echo "--- single-node torchrun, 1 proc, trivial script (40s timeout):"
cat > /tmp/nv_trivial.py <<'EOF'
import os, torch, torch.distributed as dist
torch.cuda.set_device(0); dist.init_process_group("nccl"); torch.cuda.synchronize()
print("TRIVIAL_OK rank", dist.get_rank(), flush=True); dist.destroy_process_group()
EOF
timeout 40 torchrun --nnodes 1 --node_rank 0 --nproc_per_node 1 --master_port 29881 /tmp/nv_trivial.py 2>&1 | grep -a -e TRIVIAL_OK -e Error -e error -e WARN | head -n 5; echo "rc=${PIPESTATUS[0]}"
