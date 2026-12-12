#!/bin/bash
# Is gdb + symbols available to breakpoint ProcessGroupMCCL::broadcastUniqueMCCLID and print the real values?
echo "gdb: $(command -v gdb || echo MISSING)"
SO=$(python3 -c "import torch_musa, os, glob; d=os.path.dirname(torch_musa.__file__); print('\n'.join(glob.glob(d+'/lib/*.so')+glob.glob(d+'/*.so')))" 2>/dev/null | head -n 20)
echo "=== torch_musa shared objects:"; echo "$SO" | sed 's/^/  /'
for f in $SO; do
  n=$(nm -DC "$f" 2>/dev/null | grep -c "broadcastUniqueMCCLID"); [ "$n" != 0 ] && echo "SYMBOL in $(basename $f): $n  stripped=$(file $f | grep -c 'stripped')"
done
echo "=== which .so has ProcessGroupMCCL vtable/text:"
for f in $SO; do n=$(strings "$f" 2>/dev/null | grep -c "is setting up MCCL communicator"); [ "$n" != 0 ] && echo "  $(basename $f)"; done
echo "=== debug symbols next to it?"
ls -la /usr/local/lib/python3.12/site-packages/torch_musa/lib/*.debug 2>/dev/null | head -n 3 || echo "  no .debug files"
echo "=== python: $(command -v python3)  py-bt available: $(gdb -batch -ex 'py-bt' 2>&1 | head -c 60)"
