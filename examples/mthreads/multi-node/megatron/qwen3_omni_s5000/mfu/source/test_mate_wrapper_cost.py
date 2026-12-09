"""Where does the MATE wrapper's per-call cost go?

The in-training run is slow, but the individual kernels measured at 0.7-1.6 ms, so the cost is in the
wrapper: stacking 32 weights, building m_indices from split sizes, or the interaction with autograd.
This reproduces the real call pattern offline -- variable total row counts and variable expert splits,
as observed in training (71916 / 67472 / 63008) -- and times each piece against TE's own operator.

    python3 test_mate_wrapper_cost.py
"""
import time

import torch
import torch_musa  # noqa: F401

from transformer_engine.pytorch import GroupedLinear
from mate.deep_gemm import (
    m_grouped_bf16_gemm_nt_contiguous,
    ragged_k_moe_gemm_16bit,
    ragged_m_moe_gemm_16bit,
)

HIDDEN, OUT, EXPERTS = 2048, 1536, 32
dev = torch.device("musa:0")
torch.manual_seed(0)


class Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, m_indices, counts, cached_stack, *weights):
        # Use the prebuilt stacked tensor when the weights have not changed, as in training between steps.
        stacked = cached_stack
        out = torch.empty(x.shape[0], stacked.shape[1], dtype=x.dtype, device=x.device)
        m_grouped_bf16_gemm_nt_contiguous(x, stacked, out, m_indices)
        ctx.save_for_backward(x, stacked, m_indices, counts)
        ctx.weight_count = len(weights)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, stacked, m_indices, counts = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        dgrad = torch.empty_like(x)
        ragged_m_moe_gemm_16bit(grad_out, stacked.transpose(1, 2).contiguous(), m_indices, dgrad)
        wgrad = torch.empty_like(stacked)
        ragged_k_moe_gemm_16bit(grad_out, x, counts, wgrad)
        return tuple([dgrad, None, None, None] + [wgrad[i] for i in range(ctx.weight_count)])


def splits_for(total, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    weights = torch.rand(EXPERTS, generator=g)
    counts = (weights / weights.sum() * total).floor().to(torch.int64)
    counts[-1] += total - counts.sum()
    return counts


def main():
    layer = GroupedLinear(EXPERTS, HIDDEN, OUT, bias=False, params_dtype=torch.bfloat16).to(dev)
    torch.musa.synchronize()
    weights = [getattr(layer, f"weight{i}") for i in range(EXPERTS)]
    for w in weights:
        w.requires_grad_(True)
        with torch.no_grad():
            w.normal_(0, 0.02)
    torch.musa.synchronize()

    totals = [71916, 67472, 63008, 59748]
    xs = [(torch.randn(t, HIDDEN, device=dev) * 0.5).to(torch.bfloat16) for t in totals]
    torch.musa.synchronize()

    # --- baseline: TE operator ------------------------------------------------
    te_times = []
    for x in xs:
        xr = x.detach().clone().requires_grad_(True)
        xr.grad = None
        splits = splits_for(x.shape[0]).tolist()
        t0 = time.perf_counter()
        y = layer(xr, splits)
        y.float().pow(2).sum().backward()
        torch.musa.synchronize()
        te_times.append((time.perf_counter() - t0) * 1e3)
        for w in weights:
            w.grad = None
    print(f"TE operator fwd+bwd:        {[round(t, 2) for t in te_times]} ms")

    # --- MATE wrapper, pieces timed separately -------------------------------
    stacked = torch.stack([w.detach() for w in weights], 0)      # would be refreshed per optimizer step
    torch.musa.synchronize()

    piece = {"stack": 0.0, "indices": 0.0, "fwd": 0.0, "bwd": 0.0}
    total_times = []
    for x in xs:
        xr = x.detach().clone().requires_grad_(True)
        xr.grad = None
        t_start = time.perf_counter()

        t0 = time.perf_counter()
        counts_cpu = splits_for(x.shape[0])
        counts = counts_cpu.to(torch.int32).to(dev)
        m_indices = torch.repeat_interleave(
            torch.arange(EXPERTS, dtype=torch.int32, device=dev), counts)
        piece["indices"] += (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        y = Fn.apply(xr, m_indices, counts, stacked, *weights)
        y.float().pow(2).sum().backward()
        torch.musa.synchronize()
        piece["fwd"] += (time.perf_counter() - t0) * 1e3
        total_times.append((time.perf_counter() - t_start) * 1e3)
        for w in weights:
            w.grad = None
    print(f"MATE wrapper fwd+bwd:       {[round(t, 2) for t in total_times]} ms")
    print(f"  of which indices build:   {piece['indices']:.2f} ms total")
    print(f"  forward (kernel only):    {piece['fwd']:.2f} ms total")

    # Explicit per-piece timing at one shape.
    x = xs[0]
    xr = x.detach().clone().requires_grad_(True)
    counts = splits_for(x.shape[0]).to(torch.int32).to(dev)
    m_indices = torch.repeat_interleave(torch.arange(EXPERTS, dtype=torch.int32, device=dev), counts)
    out = torch.empty(x.shape[0], OUT, dtype=torch.bfloat16, device=dev)
    torch.musa.synchronize()
    t0 = time.perf_counter()
    m_grouped_bf16_gemm_nt_contiguous(xr.detach(), stacked, out, m_indices)
    torch.musa.synchronize()
    print(f"  forward kernel alone:     {1e3 * (time.perf_counter() - t0):.2f} ms")
    grad = torch.randn_like(out)
    dgrad = torch.empty_like(xr.detach())
    t0 = time.perf_counter()
    ragged_m_moe_gemm_16bit(grad, stacked.transpose(1, 2).contiguous(), m_indices, dgrad)
    torch.musa.synchronize()
    print(f"  dgrad kernel alone:       {1e3 * (time.perf_counter() - t0):.2f} ms")
    wgrad = torch.empty_like(stacked)
    t0 = time.perf_counter()
    ragged_k_moe_gemm_16bit(grad, xr.detach(), counts, wgrad)
    torch.musa.synchronize()
    print(f"  wgrad kernel alone:       {1e3 * (time.perf_counter() - t0):.2f} ms")


if __name__ == "__main__":
    main()
