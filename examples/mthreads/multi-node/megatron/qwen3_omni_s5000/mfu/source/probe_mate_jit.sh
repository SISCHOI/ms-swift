#!/bin/bash
# Where deep_gemm's JIT ("mate") keeps its generated kernels, whether the location can be set per
# process, and whether concurrent compilation into one directory is protected by a lock.
P=$(python3 -c "import mate, os; print(os.path.dirname(mate.__file__))" 2>/dev/null | tail -n 1)
echo "mate package: $P"
echo "== environment variables read by mate"
grep -rn -e "environ" -e "getenv" "$P" --include=*.py 2>/dev/null | head -n 16 | cut -c1-200
echo "== cache directory logic"
grep -rn -e "\.cache" -e "cache_dir" -e "CACHE" "$P" --include=*.py 2>/dev/null | head -n 14 | cut -c1-200
echo "== file locking"
grep -rln -e "fcntl" -e "flock" -e "FileLock" -e "lockfile" "$P" --include=*.py 2>/dev/null | head -n 8
echo "== deep_gemm's own env"
D=$(python3 -c "import deep_gemm, os; print(os.path.dirname(deep_gemm.__file__))" 2>/dev/null | tail -n 1)
grep -rn -e "environ" -e "getenv" "$D" --include=*.py 2>/dev/null | head -n 10 | cut -c1-200
echo "== tvm_ffi cache env (the kernels are loaded through apache-tvm-ffi)"
python3 -c "import tvm_ffi, os; print(os.path.dirname(tvm_ffi.__file__))" 2>/dev/null | tail -n 1
ls /root/.cache/ 2>/dev/null
