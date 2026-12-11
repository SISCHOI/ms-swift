#!/bin/bash
# Does 232 have a system torch (outside ~/.local) that matches 231's 2.9.1? Read-only check.
echo "host=$(hostname)"
echo "--- with user site (default):"; python3 -c "import torch; print(torch.__version__, torch.__file__)" 2>&1 | tail -n 1
echo "--- with PYTHONNOUSERSITE=1:"; PYTHONNOUSERSITE=1 python3 -c "import torch; print(torch.__version__, torch.__file__)" 2>&1 | tail -n 1
echo "--- system torchrun with NOUSERSITE:"; PYTHONNOUSERSITE=1 command -v torchrun; PYTHONNOUSERSITE=1 python3 -m torch.distributed.run --version 2>&1 | tail -n 1
echo "--- nccl seen by system torch:"; PYTHONNOUSERSITE=1 python3 -c "import torch; print(torch.cuda.nccl.version())" 2>&1 | tail -n 1
