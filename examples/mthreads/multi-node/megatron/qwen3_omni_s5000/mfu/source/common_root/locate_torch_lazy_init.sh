#!/bin/bash
# Locate torch's lazy-init / UniqueId-broadcast logic for a second communicator. Read-only.
PY_SITE=$(python3 -c "import torch, os; print(os.path.dirname(torch.__file__))")
echo "torch=$PY_SITE  version=$(python3 -c 'import torch; print(torch.__version__)')"
echo "=== python side: where is the lazy 2-rank comm created for an unbatched P2P op?"
grep -rn "lazy" "$PY_SITE/distributed/distributed_c10d.py" | grep -i -e "init" -e "communicator" -e "p2p" | head -n 8 | cut -c1-170
echo "=== the warning text we saw:"
grep -rn "An unbatched P2P op" "$PY_SITE/distributed/" 2>/dev/null | head -n 3 | cut -c1-170
echo "=== UniqueId / broadcast logic in python:"
grep -rn -e "_broadcast_ncclUniqueId" -e "ncclUniqueId" -e "get_unique_id\|_get_unique_id" "$PY_SITE/distributed/distributed_c10d.py" | head -n 8 | cut -c1-170
echo "=== C++ side:"
CXX=$(find "$PY_SITE/lib" -name "ProcessGroupNCCL*.so" -o -name "libtorch_cuda*.so" 2>/dev/null | head -n 2); echo "bins: $CXX"
strings "$PY_SITE/lib/libtorch_cuda.so" 2>/dev/null | grep -e "unbatched P2P" -e "lazy initialization" | head -n 3
echo "=== is there an eager-init / lazy switch?"
grep -rn -e "TORCH_NCCL" -e "lazy_init" -e "eager" "$PY_SITE/distributed/distributed_c10d.py" | head -n 6 | cut -c1-170
