/* Minimal, frame-walk-free __stack_chk_fail interceptor. The stack is already corrupted when this
 * runs, so we must NOT call backtrace() (it walks the frame chain and segfaults -- verified).
 * Instead read the return address register (still intact in the register/canonical slot), resolve
 * it with dladdr (no stack walking), print "module+offset symbol", and _exit immediately.
 *   gcc -shared -fPIC -O0 -o libcatch_smash.so catch_smash.c -ldl
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void report(void *ra, const char *tag) {
    char buf[512];
    Dl_info info;
    int n = 0;
    if (ra && dladdr(ra, &info) && info.dli_fname) {
        n = snprintf(buf, sizeof buf,
                     "\n===== CATCH_SMASH %s pid=%d  faulting-frame-return=%p  %s+0x%lx (%s) =====\n",
                     tag, (int)getpid(), ra, info.dli_fname,
                     (unsigned long)((char *)ra - (char *)info.dli_fbase),
                     info.dli_sname ? info.dli_sname : "?");
    } else {
        n = snprintf(buf, sizeof buf, "\n===== CATCH_SMASH %s pid=%d  return=%p (unresolved) =====\n",
                     tag, (int)getpid(), ra);
    }
    write(2, buf, n);                       /* write, not fprintf: no stdio locking, no heap */
}

__attribute__((noinline)) void __stack_chk_fail(void) {
    void *ra = __builtin_return_address(0);
    report(ra, "__stack_chk_fail");
    signal(SIGABRT, SIG_DFL);
    _exit(134);                              /* do not abort(): it may walk the broken stack */
}

__attribute__((noinline)) void __stack_chk_fail_local(void) {
    void *ra = __builtin_return_address(0);
    report(ra, "__stack_chk_fail_local");
    _exit(134);
}

void __fortify_fail(const char *msg) {
    void *ra = __builtin_return_address(0);
    char buf[256];
    int n = snprintf(buf, sizeof buf, "\n===== CATCH_SMASH __fortify_fail(%s) pid=%d =====\n",
                     msg ? msg : "?", (int)getpid());
    write(2, buf, n);
    report(ra, "__fortify_fail");
    _exit(134);
}
