#!/bin/bash
# Build + self-test the canary interceptor, showing every step's real output.
set -u
D=/repro/three_issues/issue1_roce_multirank
cd "$D"
echo "== gcc: $(command -v gcc || echo MISSING)"
gcc -shared -fPIC -o libcatch_smash.so catch_smash.c -ldl; echo "build .so rc=$?"; ls -la libcatch_smash.so 2>&1 | cut -c1-80
gcc -fstack-protector-strong -O0 -o smash_selftest smash_selftest.c; echo "build selftest rc=$?"
echo "== symbols exported by the .so:"; nm -D libcatch_smash.so | grep -E "stack_chk_fail|fortify_fail"
echo "== run WITHOUT preload (expect glibc's own 'stack smashing detected'):"
./smash_selftest; echo "rc=$?"
echo "== run WITH preload (expect CATCH_SMASH backtrace):"
LD_PRELOAD=$D/libcatch_smash.so ./smash_selftest; echo "rc=$?"
