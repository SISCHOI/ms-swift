"""Is the MATE grouped GEMM recompiling when the expert row counts change?

The in-training attempt stalled with variable expert row counts (71916 / 67472 / 63008 / 59748 across
ranks on one layer). MATE's grouped kernels compile per shape, so this measures the hypothesis
directly: repeated calls with identical counts against calls with shuffled counts, and then the
masked variant, which is supposed to take a fixed token budget.

    python3 test_mate_shape_stability.py
"""
import time

import torch
import torch_musa  # noqa: F401

from mate.deep_gemm import m_grouped_bf16_gemm_nt_contiguous

HIDDEN, OUT, EXPERTS = 2048, 1536, 32
TOTAL_ROWS = 65536
dev = torch.device("musa:0")
torch.manual_seed(0)


def run(x, w, counts, iterations=6, label=""):
    """Time repeated calls; the first call pays compilation, the rest show steady state."""
    torch.musa.synchronize()
    per_call = []
    for _ in range(iterations):
        m_indices = torch.repeat_interleave(
            torch.arange(EXPERTS, dtype=torch.int32, device=dev), counts)
        out = torch.empty(TOTAL_ROWS, OUT, dtype=torch.bfloat16, device=dev)
        t0 = time.perf_counter()
        m_grouped_bf16_gemm_nt_contiguous(x, w, out, m_indices)
        torch.musa.synchronize()
        per_call.append(time.perf_counter() - t0)
    steady = sorted(per_call[1:])
    print(f"{label:34s} first {per_call[0] * 1e3:7.2f} ms | steady median "
          f"{steady[len(steady) // 2] * 1e3:7.3f} ms | max {steady[-1] * 1e3:7.2f} ms")
    return per_call


def main():
    x = (torch.randn(TOTAL_ROWS, HIDDEN, device=dev) * 0.5).to(torch.bfloat16)
    w = (torch.randn(EXPERTS, OUT, HIDDEN, device=dev) * 0.02).to(torch.bfloat16)
    torch.musa.synchronize()

    uniform = torch.full((EXPERTS,), TOTAL_ROWS // EXPERTS, dtype=torch.int32, device=dev)
    run(x, w, uniform, label="same counts every call")

    # Ragged counts that change every call, as in training (every expert gets a different number).
    def ragged(seed):
        g = torch.Generator(device="cpu").manual_seed(seed)
        weights = torch.rand(EXPERTS, generator=g)
        counts = (weights / weights.sum() * TOTAL_ROWS).floor().to(torch.int64)
        counts[-1] += TOTAL_ROWS - counts.sum()
        return counts.to(torch.int32).to(dev)

    torch.musa.synchronize()
    per_call = []
    for call in range(6):
        counts = ragged(1000 + call)
        m_indices = torch.repeat_interleave(
            torch.arange(EXPERTS, dtype=torch.int32, device=dev), counts)
        out = torch.empty(TOTAL_ROWS, OUT, dtype=torch.bfloat16, device=dev)
        t0 = time.perf_counter()
        m_grouped_bf16_gemm_nt_contiguous(x, w, out, m_indices)
        torch.musa.synchronize()
        per_call.append(time.perf_counter() - t0)
    print(f"{'different counts every call':34s} first {per_call[0] * 1e3:7.2f} ms | later "
          f"{[round(p * 1e3, 2) for p in per_call[1:]]} ms")

    # Does the total row count also trigger a compile? In training the routed row count changes every
    # micro-batch, and 71916 / 67472 / 63008 / 59748 were the per-rank totals on one layer.
    for total in (65536, 65000, 66000, 65536):
        counts_t = torch.full((EXPERTS,), total // EXPERTS, dtype=torch.int32, device=dev)
        counts_t[-1] += total - int(counts_t.sum())
        m_indices = torch.repeat_interleave(
            torch.arange(EXPERTS, dtype=torch.int32, device=dev), counts_t)
        out = torch.empty(total, OUT, dtype=torch.bfloat16, device=dev)
        t0 = time.perf_counter()
        m_grouped_bf16_gemm_nt_contiguous(x[:total], w, out, m_indices)
        torch.musa.synchronize()
        print(f"total rows {total:6d} -> {1e3 * (time.perf_counter() - t0):7.2f} ms")

    # Masked variant: fixed token budget, masked token info instead of exact counts.
    try:
        from mate.deep_gemm import masked_moe_gemm_16bit
        masked = torch.full((EXPERTS,), TOTAL_ROWS // EXPERTS, dtype=torch.int32, device=dev)
        out = torch.empty(TOTAL_ROWS, OUT, dtype=torch.bfloat16, device=dev)
        t0 = time.perf_counter()
        masked_moe_gemm_16bit(x, w, masked, out, TOTAL_ROWS)
        torch.musa.synchronize()
        print(f"{'masked_moe_gemm_16bit (fixed budget)':34s} first call {1e3 * (time.perf_counter() - t0):.2f} ms")
        times = []
        for _ in range(4):
            t0 = time.perf_counter()
            masked_moe_gemm_16bit(x, w, masked, out, TOTAL_ROWS)
            torch.musa.synchronize()
            times.append(1e3 * (time.perf_counter() - t0))
        print(f"{'masked steady':34s} {[round(t, 2) for t in times]} ms")
    except Exception as exc:  # noqa: BLE001
        print(f"masked_moe_gemm_16bit not usable: {type(exc).__name__}: {str(exc)[:180]}")


if __name__ == "__main__":
    main()
