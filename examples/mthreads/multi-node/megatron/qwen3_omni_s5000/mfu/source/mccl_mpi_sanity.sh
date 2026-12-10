#!/bin/bash
# MPI sanity from the .16 container: 16 ranks, 8 per node, then list the p2p binaries.
export PATH=/usr/local/openmpi/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/musa/lib:/usr/local/musa/mudnn/lib:/usr/local/musa/lib/llvm/lib:/usr/local/openmpi/lib:${LD_LIBRARY_PATH:-}
echo "== mpirun version"; mpirun --version 2>&1 | head -n 2
echo "== hostfile"
cat > /root/hostfile_mccl <<EOF
10.121.32.16 slots=8
10.121.32.17 slots=8
EOF
cat /root/hostfile_mccl
echo "== 16-rank placement test"
mpirun --allow-run-as-root -hostfile /root/hostfile_mccl -np 16 \
  --mca plm_rsh_args "-p 2222" \
  --mca btl_tcp_if_include bond0 \
  -x PATH -x LD_LIBRARY_PATH \
  bash -c 'echo "rank=$OMPI_COMM_WORLD_RANK host=$(hostname)":' 2>&1 | sort -t= -k1 | head -n 20
echo "== p2p binaries inside container"
ls /usr/local/musa/mccl_test/ | grep -e sendrecv -e p2p -e hypercube
