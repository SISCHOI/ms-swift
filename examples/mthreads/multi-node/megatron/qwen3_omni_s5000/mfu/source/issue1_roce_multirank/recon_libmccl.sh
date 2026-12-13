#!/bin/bash
# Static recon on libmccl: which functions reference __stack_chk_fail (canary-protected) AND are on
# the IB / bootstrap / topology path? Narrows where a stack smash can originate without needing a repro.
SO=/usr/local/musa/lib/libmccl.so.2
echo "lib=$SO size=$(stat -c %s $SO) stripped=$(file $SO | grep -c stripped)"
echo "== dynamic symbols total: $(nm -D $SO 2>/dev/null | wc -l)   with names: $(nm -D $SO 2>/dev/null | grep -c ' T ')"
echo "== functions whose name hints at IB/bootstrap/topo/socket/transport:"
nm -DC $SO 2>/dev/null | awk '$2=="T"||$2=="t"{print $3}' | grep -i -E "ib|boot|topo|socket|net|transport|connect|graph|ring|tree|channel|proxy|GID|gid|roce|init" | head -n 60
echo "== does libmccl import __stack_chk_fail (canary-protected build)?"
nm -D $SO 2>/dev/null | grep -E "__stack_chk_fail|__fortify_fail|__memcpy_chk|__sprintf_chk|__snprintf_chk" | head -n 6
echo "== strings that look like format strings with fixed buffers on the IB path:"
strings $SO | grep -E "^%[0-9]*[ds].*%[0-9]*[ds]" | head -n 12
strings $SO | grep -i -E "NET/IB|ib_iface|GID|roce|bootstrap" | head -n 14
