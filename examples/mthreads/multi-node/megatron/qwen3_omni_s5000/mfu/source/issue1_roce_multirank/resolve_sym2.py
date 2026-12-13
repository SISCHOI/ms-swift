#!/usr/bin/env python3
"""Static (local) symbols are not in nm -D. The library is not stripped, so read .symtab too and
find every symbol (global or local) at or below the offset -- this should name the real function."""
import subprocess, sys
SO = "/usr/local/musa/lib/libmccl.so.2"
offs = [int(a, 16) for a in sys.argv[1:]] or [0xe06c9]
out = subprocess.run(["nm", "--defined-only", "-S", SO], capture_output=True, text=True)   # -S = with sizes
lines = out.stdout.splitlines()
print(f"nm -S lines={len(lines)}  stderr={out.stderr.strip()[:120]}")
syms = []
for line in lines:
    p = line.split()
    # "addr size type name" or "addr type name"
    try:
        if len(p) == 4:
            syms.append((int(p[0], 16), int(p[1], 16), p[2], p[3]))
        elif len(p) == 3:
            syms.append((int(p[0], 16), 0, p[1], p[2]))
    except ValueError:
        pass
syms.sort()
print(f"total symbols (all types): {len(syms)}")
for off in offs:
    print(f"\n=== offset 0x{off:x}")
    cands = [s for s in syms if s[0] <= off and (s[2] in "TtWw") and (s[1] == 0 or off < s[0] + s[1])]
    for s in cands[-5:]:
        inside = off - s[0]
        sz = f"size=0x{s[1]:x}" if s[1] else "size=?"
        print(f"  0x{s[0]:x} {sz:12s} {s[2]}  {s[3]}   (+0x{inside:x} = {inside} into it)")
    exact = [s for s in syms if s[0] <= off < s[0] + s[1]] if any(s[1] for s in syms) else []
    for s in exact:
        print(f"  EXACT (size-bounded): 0x{s[0]:x} size=0x{s[1]:x} {s[2]} {s[3]}  +0x{off-s[0]:x}")
    # show the ones immediately around
    idx = max(i for i, s in enumerate(syms) if s[0] <= off)
    print("  around:")
    for s in syms[max(0, idx-4): idx+3]:
        mark = "  <==" if s[0] <= off < s[0] + max(s[1], 1) else ""
        print(f"    0x{s[0]:x} sz=0x{s[1]:x} {s[2]} {s[3][:70]}{mark}")
