"""Prototype: keep TE's per-expert parameters, replace the operator with MATE.

TE stores one parameter per expert (weight0..weightN) and computes its gradients inside its own
autograd Function, so its backward cannot be hooked. But the module's forward can be replaced
outright: a custom Function can read those same parameters, stack them for MATE's grouped kernels, and
produce the gradients for each parameter itself. Parameters, checkpoint names, DDP mapping and the
optimizer then stay exactly as they are -- only the arithmetic moves.

This test builds a TE GroupedLinear, swaps its forward for the custom path, and compares forward,
input gradient and every per-expert weight gradient against TE's own result. It also times the
stacking and scattering so the added cost can be weighed against the 2.38x wgrad saving.

    python3 test_mate_param_keep.py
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
ROWS_PER_EXPERT = 2048
dev = torch.device("musa:0")
torch.manual_seed(0)

_STACK_CACHE = {}


def _stacked(weights):
    key = tuple(id(w) for w in weights)
    cached = _STACK_CACHE.get(key)
    if cached is None or cached[1] != weights[0]._version:
        cached = (torch.stack(weights, dim=0), weights[0]._version)
        _STACK_CACHE[key] = cached
    return cached[0]


class MateGroupedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, m_indices, counts, *weights):
        stacked = torch.stack(weights, dim=0)          # [E, N, K]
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
        grads = [dgrad, None, None] + [wgrad[i] for i in range(ctx.weight_count)]
        return tuple(grads)


def main():
    m_splits = [ROWS_PER_EXPERT] * EXPERTS
    total = sum(m_splits)
    x = (torch.randn(total, HIDDEN, device=dev) * 0.5).to(torch.bfloat16)
    m_indices = torch.repeat_interleave(
        torch.arange(EXPERTS, device=dev, dtype=torch.int32),
        torch.tensor(m_splits, device=dev, dtype=torch.int32))
    counts = torch.full((EXPERTS,), ROWS_PER_EXPERT, dtype=torch.int32, device=dev)

    layer = GroupedLinear(EXPERTS, HIDDEN, OUT, bias=False, params_dtype=torch.bfloat16).to(dev)
    torch.musa.synchronize()
    for i in range(EXPERTS):
        getattr(layer, f"weight{i}").requires_grad_(True)
    with torch.no_grad():
        for i in range(EXPERTS):
            getattr(layer, f"weight{i}").normal_(0, 0.02)
    torch.musa.synchronize()

    # Reference through TE's own operator and autograd.
    weights_ref = [getattr(layer, f"weight{i}") for i in range(EXPERTS)]
    x_ref = x.detach().clone().requires_grad_(True)
    y_ref = torch.nn.functional.linear  # placeholder to keep import list honest
    y_ref = torch.empty(total, OUT, dtype=torch.bfloat16, device=dev)
    stacked_ref = torch.stack([w.detach() for w in weights_ref], 0)
    m_grouped_bf16_gemm_nt_contiguous(x_ref, stacked_ref, y_ref, m_indices)  # same kernel, no autograd
    with torch.no_grad():
        y_te = layer(x, m_splits)                       # TE operator for comparison
    torch.musa.synchronize()
    print(f"TE vs MATE forward: max abs {(y_te.float() - y_ref.float()).abs().max().item():.3e}")

    # Reference gradients through TE autograd.
    x_te = x.detach().clone().requires_grad_(True)
    y_te2 = layer(x_te, m_splits)
    (y_te2.float().pow(2).sum()).backward()
    grad_x_te = x_te.grad.detach().clone()
    grad_w_te = [getattr(layer, f"weight{i}").grad.detach().clone() for i in range(EXPERTS)]
    for i in range(EXPERTS):
        getattr(layer, f"weight{i}").grad = None

    # Custom path: same parameters, replaced operator.
    x_m = x.detach().clone().requires_grad_(True)
    y_m = MateGroupedFn.apply(x_m, m_indices, counts, *[getattr(layer, f"weight{i}") for i in range(EXPERTS)])
    (y_m.float().pow(2).sum()).backward()
    grad_x_m = x_m.grad.detach().clone()
    grad_w_m = [getattr(layer, f"weight{i}").grad.detach().clone() for i in range(EXPERTS)]
    torch.musa.synchronize()

    def cmp(label, a, b):
        diff = (a.float() - b.float()).abs().max().item()
        scale = b.float().abs().max().clamp_min(1e-6).item()
        print(f"{label:22s} max abs {diff:.4e}  rel {diff / scale:.3e}  "
              f"{'MATCH' if diff / scale < 2e-2 else 'DIFFERS'}")

    cmp("forward", y_m, y_te2)
    cmp("grad_input", grad_x_m, grad_x_te)
    worst = max((gm.float() - gt.float()).abs().max().item() for gm, gt in zip(grad_w_m, grad_w_te))
    scale = max(gt.float().abs().max().item() for gt in grad_w_te)
    print(f"{'grad_weight (worst)':22s} max abs {worst:.4e}  rel {worst / scale:.3e}  "
          f"{'MATCH' if worst / scale < 2e-2 else 'DIFFERS'}")

    # Cost of stacking the weights and scattering the gradients, per call.
    weights = [getattr(layer, f"weight{i}") for i in range(EXPERTS)]
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(3):
        torch.stack(weights, dim=0)
    torch.musa.synchronize()
    print(f"stack cost  {(time.perf_counter() - t0) / 3 * 1e3:.3f} ms "
          f"({EXPERTS * OUT * HIDDEN * 2 / 2**20:.0f} MiB)")
    grad_stack = torch.randn(EXPERTS, OUT, HIDDEN, device=dev, dtype=torch.bfloat16)
    targets = [torch.empty(OUT, HIDDEN, device=dev, dtype=torch.bfloat16) for _ in range(EXPERTS)]
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(3):
        for i, t in enumerate(targets):
            t.copy_(grad_stack[i])
    torch.musa.synchronize()
    print(f"scatter cost {(time.perf_counter() - t0) / 3 * 1e3:.3f} ms")


if __name__ == "__main__":
    main()
