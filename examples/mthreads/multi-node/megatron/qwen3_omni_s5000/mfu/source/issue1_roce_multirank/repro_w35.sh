#!/bin/bash
# Issue-1b reproduction on worker35030/31 (no NFS here; everything lives under /tmp/issue1b).
# Run on BOTH hosts. Shape A = 8 procs/node over RoCE, torchrun, LD_PRELOAD the canary interceptor.
#   node_rank=0|1 [HCA=mlx5_X:1] [PORT=29871] bash repro_w35.sh
# Prints: smash count, CATCH_SMASH return addresses (expect libmccl.so.2+0xe06c9 if same build), MCCL path lines.
set -u
NR=${node_rank:?}; PORT=${PORT:-29871}
MASTER=$( [ "$NR" = 0 ] && echo 10.20.35.30 || echo 10.20.35.31 ); MASTER=10.20.35.30
D=/tmp/issue1b; mkdir -p $D; cd $D
IMG=$(docker images --format '{{.Repository}}:{{.Tag}}' | grep 'musa4.3.10-torch2.9.0.post1' | grep -v -E 'joybuilder|<none>' | head -n1)
# pick the first 400G RoCE device as HCA unless given
HCA=${HCA:-$(for d in /sys/class/infiniband/mlx5_*; do [ "$(cat $d/ports/1/rate 2>/dev/null | awk '{print $1}')" = 400 ] && basename $d && break; done)}
echo "host=$(hostname) img=$IMG hca=$HCA:$NR master=$MASTER port=$PORT"
# build interceptor if missing
[ -f $D/libcatch_smash.so ] || { cat > $D/catch_smash.c <<'EOF'
#define _GNU_SOURCE
#include <dlfcn.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
static void report(void *ra, const char *tag){char buf[512];Dl_info info;int n;
 if(ra&&dladdr(ra,&info)&&info.dli_fname)n=snprintf(buf,sizeof buf,"\n===== CATCH_SMASH %s pid=%d faulting-frame-return=%p %s+0x%lx (%s) =====\n",tag,(int)getpid(),ra,info.dli_fname,(unsigned long)((char*)ra-(char*)info.dli_fbase),info.dli_sname?info.dli_sname:"?");
 else n=snprintf(buf,sizeof buf,"\n===== CATCH_SMASH %s pid=%d return=%p (unresolved) =====\n",tag,(int)getpid(),ra);
 write(2,buf,n);}
__attribute__((noinline)) void __stack_chk_fail(void){report(__builtin_return_address(0),"__stack_chk_fail");signal(SIGABRT,SIG_DFL);_exit(134);}
__attribute__((noinline)) void __stack_chk_fail_local(void){report(__builtin_return_address(0),"__stack_chk_fail_local");_exit(134);}
void __fortify_fail(const char*msg){report(__builtin_return_address(0),"__fortify_fail");_exit(134);}
EOF
 docker run --rm --entrypoint bash -v $D:$D "$IMG" -c "gcc -shared -fPIC -O0 -o $D/libcatch_smash.so $D/catch_smash.c -ldl" ; }
cat > $D/probe.py <<'EOF'
import os, torch, torch_musa, torch.distributed as dist
from datetime import timedelta
torch.musa.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("mccl", timeout=timedelta(seconds=120))
x = torch.ones(1 << 19, dtype=torch.float32, device="musa") * (dist.get_rank() + 1)
dist.all_reduce(x); torch.musa.synchronize()
print(f"RANK {dist.get_rank()} allreduce ok=True", flush=True); dist.destroy_process_group()
EOF
GID=$(cat /sys/class/infiniband/${HCA%%:*}/ports/1/gids/3 2>/dev/null | grep -v 0000 >/dev/null && echo 3 || echo 0)
timeout 300 docker run --rm --network=host --ipc=host --ulimit memlock=-1 --device=/dev/infiniband \
  -e MTHREADS_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -e LD_PRELOAD=$D/libcatch_smash.so \
  -e MCCL_SOCKET_IFNAME=bond0 -e MCCL_IB_HCA=$HCA -e MCCL_IB_GID_INDEX=$GID -e MCCL_IB_ROCE_VERSION_NUM=2 \
  -e MCCL_DEBUG=INFO -e MCCL_DEBUG_SUBSYS=INIT,NET -v $D:$D -w $D --entrypoint bash "$IMG" \
  -c "torchrun --nnodes 2 --node_rank $NR --nproc_per_node 8 --master_addr $MASTER --master_port $PORT $D/probe.py" \
  > $D/node$NR.log 2>&1
echo "node$NR rc=$? smash=$(grep -a -c 'stack smashing' $D/node$NR.log) ok=$(grep -a -c 'allreduce ok=True' $D/node$NR.log) catch=$(grep -a -c CATCH_SMASH $D/node$NR.log)"
grep -a CATCH_SMASH $D/node$NR.log | head -n 3
grep -a -e 'NET/IB : Using' -e 'Using network' -e 'MCCL WARN' $D/node$NR.log | sed 's/^.*MCCL //' | sort | uniq -c | sort -rn | head -n 4 | cut -c1-170
echo "libmccl md5=$(docker run --rm --entrypoint bash "$IMG" -c 'md5sum /usr/local/musa/lib/libmccl.so.2 | cut -c1-12' 2>/dev/null)"
