#!/usr/bin/env python3
"""Resolve libmccl.so.2+<off> to a symbol using nm -D output (no gawk dependencies)."""
import subprocess, sys, os
SO = "/usr/local/musa/lib/libmccl.so.2"
offs = [int(a, 16) for a in sys.argv[1:]] or [0xe06c9]
nm = subprocess.run(["nm", "-D", "--defined-only", SO], capture_output=True, text=True).stdout
syms = []
for line in nm.splitlines():
    p = line.split()
    if len(p) == 3 and p[1] in ("T", "t"):
        try: syms.append((int(p[0], 16), p[2]))
        except ValueError: pass
syms.sort()
print(f"{SO}: {len(syms)} function symbols, stripped={subprocess.run(['file', SO], capture_output=True, text=True).stdout.count('stripped')}")
for off in offs:
    below = [s for s in syms if s[0] <= off]
    above = [s for s in syms if s[0] > off]
    b = below[-1] if below else None; a = above[0] if above else None
    print(f"\noffset 0x{off:x} ({off}):")
    if b: print(f"  nearest below : 0x{b[0]:x}  {b[1]}   (+0x{off-b[0]:x} = {off-b[0]} bytes into it)")
    if a: print(f"  nearest above : 0x{a[0]:x}  {a[1]}   (function size <= 0x{a[0]-b[0]:x} = {a[0]-b[0]} bytes)" if b else f"  nearest above : 0x{a[0]:x}  {a[1]}")
    # what lies in the 0x600 bytes before, to show the neighbourhood
    print("  neighbourhood (prev 6 / next 3):")
    idx = syms.index(b) if b else 0
    for s in syms[max(0, idx-6): idx+4]:
        mark = " <== faulting" if s == b else ""
        print(f"    0x{s[0]:x}  {s[1]}{mark}")
