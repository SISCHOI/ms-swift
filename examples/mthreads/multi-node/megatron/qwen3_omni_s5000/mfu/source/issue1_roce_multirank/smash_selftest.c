/* Self-test for catch_smash.c: deliberately overwrite a canary-protected local array so the
 * protector calls __stack_chk_fail. Verifies the interceptor prints a backtrace with symbols.
 *   gcc -fstack-protector-strong -o smash_selftest smash_selftest.c
 *   LD_PRELOAD=./libcatch_smash.so ./smash_selftest
 */
#include <stdio.h>
#include <string.h>
__attribute__((noinline)) static void victim(long i) {
    volatile long canary_sink = 0x5a5a5a5a;
    char small[16];
    memset(small, 0x41, 64);          /* overwrites past small[16] -> smashes the canary */
    canary_sink = small[0];
    printf("victim done (should not reach here cleanly)\n");
}
int main(void) {
    victim(42);
    printf("main: returned\n");
    return 0;
}
