"""Do the ragged backward kernels recompile when the expert row counts change?

The forward grouped GEMM turned out to be shape-agnostic (one 4 s build, then 1.6 ms for every count
distribution and every total). The in-training stall therefore has to come from somewhere else, and the
ragged K/M kernels used for the weight and input gradients are the prime suspect: they take per-expert
counts, which change every micro-batch.

    python3 test_mate_ragged_stability.py
"""
import time

import torch
import torch_musa  # noqa: F401

from mate.deep_gemm import ragged_k_moe_gemm_16bit, ragged_m_moe_gemm_16bit

HIDDEN, OUT, EXPERTS = 2048, 768, 32
TOTAL_ROWS = 65536
dev = torch.device("musa:0")
torch.manual_seed(0)


def counts_uniform(rows_per_expert):
    return torch.full((EXPERTS,), rows_per_expert, dtype=torch.int32, device=dev)


def counts_ragged(seed, total=TOTAL_ROWS):
    g = torch.Generator(device="cpu").manual_seed(seed)
    weights = torch.rand(EXPERTS, generator=g)
    counts = (weights / weights.sum() * total).floor().to(torch.int64)
    counts[-1] += total - counts.sum()
    return counts.to(torch.int32).to(dev)


def time_calls(label, call, count_sets):
    times = []
    for counts in count_sets:
        kwargs = {}
        t0 = time.perf_counter()
        call(counts)
        torch.musa.synchronize()
        times.append((1e3 * (time.perf_counter() - t0)))
    print(f"{label:40s} {[round(t, 2) for t in times[:6]]} ms")


def main():
    x = (torch.randn(TOTAL_ROWS, HIDDEN, device=dev) * 0.5).to(torch.bfloat16)
    dy = (torch.randn(TOTAL_ROWS, OUT, device=dev) * 0.5).to(torch.bfloat16)
    w = (torch.randn(EXPERTS, HIDDEN, OUT, device=dev) * 0.02).to(torch.bfloat16)
    torch.musa.synchronize()

    # ragged_k: wgrad [E, OUT, HIDDEN] = dy_e^T @ x_e
    def wgrad(counts):
        out = torch.empty(EXPERTS, OUT, HIDDEN, dtype=torch.bfloat16, device=dev)
        ragged_k_moe_gemm_16bit(dy, x, counts, out)
        return out

    # ragged_m: dgrad [TOTAL, HIDDEN] = dy_e @ w_e
    def dgrad(counts):
        out = torch.empty(TOTAL_ROWS, HIDDEN, dtype=torch.bfloat16, device=dev)
        m_indices = torch.repeat_interleave(
            torch.arange(EXPERTS, dtype=torch.int32, device=dev), counts)
        ragged_m_moe_gemm_16bit(dy, w.transpose(1, 2).contiguous(), m_indices, out)
        return out

    same = counts_uniform(TOTAL_ROWS // EXPERTS)
    time_calls("wgrad, same counts", wgrad, [same] * 6)
    varied = [counts_ragged(500 + i) for i in range(6)]
    time_calls("wgrad, counts change every call", wgrad, varied)
    time_calls("dgrad, same counts", dgrad, [same] * 6)
    time_calls("dgrad, counts change every call", dgrad, varied)
    # New totals, as happens when the routed token count differs per micro-batch.
    totals = [TOTAL_ROWS, 65000, 66000]
    for total in totals:
        counts = counts_uniform(total // EXPERTS)
        counts[-1] += total - int(counts.sum())
        dy_t = dy[:total]
        x_t = x[:total]
        out = torch.empty(total, HIDDEN, dtype=torch.bfloat16, device=dev)
        m_indices = torch.repeat_interleave(
            torch.arange(EXPERTS, dtype=torch.int32, device=dev), counts)
        t0 = time.perf_counter()
        ragged_m_moe_gemm_16bit(dy_t, w.transpose(1, 2).contiguous(), m_indices, out)
        torch.musa.synchronize()
        print(f"dgrad with total {total}: {1e3 * (time.perf_counter() - t0):.2f} ms")


if __name__ == "__main__":
    main()
