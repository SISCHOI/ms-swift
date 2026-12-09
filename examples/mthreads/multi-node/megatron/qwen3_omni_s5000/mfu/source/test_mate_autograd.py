"""Numerics gate for a MATE-based expert linear: forward and both gradients against TE.

MATE's grouped GEMM reproduces TE GroupedLinear's forward exactly (`b` is TE's [E, N, K] layout and
token_info must be per row). This test goes one step further: build a custom autograd Function whose
forward is MATE's grouped GEMM and whose backward uses MATE's ragged-K (weight gradient) and ragged-M
(input gradient) kernels, then compare both gradients against TE's own autograd.

If the gradients agree to bf16 rounding, replacing the expert linear's backward is a mechanical change;
if they do not, the layout assumptions above are wrong and nothing should be integrated.

    python3 test_mate_autograd.py
"""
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


class MateGroupedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, m_indices, counts):
        total = x.shape[0]
        out = torch.empty(total, weight.shape[1], dtype=x.dtype, device=x.device)
        m_grouped_bf16_gemm_nt_contiguous(x, weight, out, m_indices)
        ctx.save_for_backward(x, weight, m_indices, counts)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, weight, m_indices, counts = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        # dgrad: per-expert dy @ W^T -> [rows, K]; MATE's NT form takes b as [E, N, K] so pass W^T.
        dgrad = torch.empty_like(x)
        ragged_m_moe_gemm_16bit(grad_out, weight.transpose(1, 2).contiguous(), m_indices, dgrad)
        # wgrad: per-expert dy^T @ x -> [N, K]
        wgrad = torch.empty_like(weight)
        ragged_k_moe_gemm_16bit(grad_out, x, counts, wgrad)
        return dgrad, wgrad, None, None


def main():
    m_splits = [ROWS_PER_EXPERT] * EXPERTS
    total = sum(m_splits)
    x = (torch.randn(total, HIDDEN, device=dev) * 0.5).to(torch.bfloat16)
    m_indices = torch.repeat_interleave(
        torch.arange(EXPERTS, device=dev, dtype=torch.int32),
        torch.tensor(m_splits, device=dev, dtype=torch.int32))
    counts = torch.full((EXPERTS,), ROWS_PER_EXPERT, dtype=torch.int32, device=dev)

    # --- reference: TE GroupedLinear with its own backward -------------------
    te_layer = GroupedLinear(EXPERTS, HIDDEN, OUT, bias=False, params_dtype=torch.bfloat16).to(dev)
    torch.musa.synchronize()
    with torch.no_grad():
        for i in range(EXPERTS):
            getattr(te_layer, f"weight{i}").normal_(0, 0.02)
    w_stack = torch.stack([getattr(te_layer, f"weight{i}").detach() for i in range(EXPERTS)], 0)  # [E,N,K]

    x_te = x.detach().clone().requires_grad_(True)
    y_te = te_layer(x_te, m_splits)
    (y_te.float().pow(2).sum()).backward()
    grad_x_te = x_te.grad.detach().clone()
    grad_w_te = torch.stack([getattr(te_layer, f"weight{i}").grad.detach() for i in range(EXPERTS)], 0)
    torch.musa.synchronize()

    # --- candidate: MATE forward and backward -------------------------------
    x_m = x.detach().clone().requires_grad_(True)
    w_m = w_stack.clone().requires_grad_(True)
    y_m = MateGroupedLinear.apply(x_m, w_m, m_indices, counts)
    (y_m.float().pow(2).sum()).backward()
    grad_x_m = x_m.grad.detach().clone()
    grad_w_m = w_m.grad.detach().clone()
    torch.musa.synchronize()

    def report(label, a, b, ref):
        diff = (a.float() - b.float()).abs()
        scale = ref.float().abs().max().clamp_min(1e-6)
        print(f"{label:18s} max abs {diff.max().item():.4e}  rel {diff.max().item() / scale.item():.3e}"
              f"  {'MATCH' if diff.max().item() / scale.item() < 2e-2 else 'DIFFERS'}")

    print(f"out shape TE {tuple(y_te.shape)} vs MATE {tuple(y_m.shape)}")
    report("forward", y_m, y_te, y_te)
    report("grad_input", grad_x_m, grad_x_te, grad_x_te)
    report("grad_weight", grad_w_m, grad_w_te, grad_w_te)


if __name__ == "__main__":
    main()
