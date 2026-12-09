"""Paired comparison of interleaved A/B trials: steady step time per trial, per-pair difference,
and the pooled effect with its spread. Same convention as mfu_from_log.py (MFU denominator 460,
steady = steps >= 2).

    python ab_pair.py A1 B1 [A2 B2 ...]

Each trial directory must contain project/logs/*/train.node0.log with `[s5000_metrics] step=N
time=Xs` lines. A1/B1, A2/B2, ... are consecutive pairs from one interleaved sequence, so the
pair difference cancels the slow drift the cluster shows across hours (82.0 -> 84.0 over one
night in earlier runs). Prints: per-trial mean/sd, per-pair delta, pooled delta +/- standard
error, and how many pairs favour A.
"""
import re
import statistics
import sys
from pathlib import Path

BATCH = 512
MODEL_FLOPS = 3 * 83.55e12
PEAK = 460e12
WORLD = 16
STEP_RE = re.compile(r"\[s5000_metrics\] step=(\d+) time=([0-9.]+)s")


def steady(trial: Path) -> list:
    logs = sorted(trial.glob("project/logs/*/train.node0.log"))
    if not logs:
        raise SystemExit(f"no train.node0.log under {trial}")
    steps = {}
    for line in logs[-1].read_text(errors="replace").splitlines():
        m = STEP_RE.search(line)
        if m:
            steps[int(m.group(1))] = float(m.group(2))
    ts = [t for s, t in sorted(steps.items()) if s >= 2]
    if not ts:
        raise SystemExit(f"{trial}: no steady step (run reached step {sorted(steps)})")
    return ts


def mfu(t: float) -> float:
    return 100 * BATCH * MODEL_FLOPS / (t * WORLD * PEAK)


def main(argv):
    if len(argv) < 3 or len(argv) % 2 == 0:
        raise SystemExit(__doc__)
    names = argv[1:]
    vals, deltas = {}, []
    for i in range(0, len(names), 2):
        a, b = Path(names[i]), Path(names[i + 1])
        ta, tb = steady(a), steady(b)
        ma, mb = statistics.mean(ta), statistics.mean(tb)
        vals[a.name], vals[b.name] = (ma, statistics.pstdev(ta), ta), (mb, statistics.pstdev(tb), tb)
        deltas.append(ma - mb)
        print(f"pair {i // 2 + 1}: {a.name} {ma:6.2f} s (+-{statistics.pstdev(ta):4.2f}, {mfu(ma):.2f}%) "
              f"| {b.name} {mb:6.2f} s (+-{statistics.pstdev(tb):4.2f}, {mfu(mb):.2f}%) "
              f"| delta {ma - mb:+.2f} s ({100 * (ma - mb) / mb:+.1f}%)")
    n = len(deltas)
    pooled = statistics.mean(deltas)
    se = statistics.stdev(deltas) / n ** 0.5 if n > 1 else float("nan")
    print(f"\npooled delta (first - second): {pooled:+.2f} s, se {se:.2f}, pairs favouring first: "
          f"{sum(1 for d in deltas if d > 0)}/{n}")
    for name, (m, sd, ts) in vals.items():
        print(f"  {name:24s} mean {m:6.2f} s sd {sd:4.2f} MFU {mfu(m):.2f}% steps {ts}")


if __name__ == "__main__":
    main(sys.argv)
