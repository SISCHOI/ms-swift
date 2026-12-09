"""Can MATE's grouped GEMM reproduce TE GroupedLinear's forward exactly?

Any replacement of the expert MLP has to match TE's numbers first: routing and dispatch stay in
Megatron, only the per-expert linear algebra moves. This test builds the same weights, runs
TE's GroupedLinear and MATE's grouped GEMM on the same row-to-expert layout, and reports which argument
layout (weight as [E, N, K] or [E, K, N]; m_indices per row or per group) matches.

    python3 test_mate_vs_te.py
"""
import torch
import torch_musa  # noqa: F401

from transformer_engine.pytorch import GroupedLinear
from mate.deep_gemm import m_grouped_bf16_gemm_nt_contiguous

HIDDEN, INTER, EXPERTS = 2048, 768, 32
ROWS_PER_EXPERT = 2048
dev = torch.device("musa:0")
torch.manual_seed(0)


def main():
    m_splits = [ROWS_PER_EXPERT] * EXPERTS
    total = sum(m_splits)
    x = (torch.randn(total, HIDDEN, device=dev) * 0.5).to(torch.bfloat16)
    te_layer = GroupedLinear(EXPERTS, HIDDEN, 2 * INTER, bias=False, params_dtype=torch.bfloat16).to(dev)
    torch.musa.synchronize()

    # TE keeps one parameter per expert (weight0..weightN), not a single stacked weight.
    weight_names = [f"weight{i}" for i in range(EXPERTS)]
    with torch.no_grad():
        for name in weight_names:
            getattr(te_layer, name).normal_(0, 0.02)
    torch.musa.synchronize()

    with torch.no_grad():
        y_te = te_layer(x, m_splits)

    w = torch.stack([getattr(te_layer, name).detach() for name in weight_names], dim=0)  # [E, out, in]
    print(f"TE weight {tuple(w.shape)} {w.dtype}, x {tuple(x.shape)}, y_te {tuple(y_te.shape)}")

    # Build the row -> expert index table MATE expects.
    m_indices = torch.repeat_interleave(
        torch.arange(EXPERTS, device=dev, dtype=torch.int32),
        torch.tensor(m_splits, device=dev, dtype=torch.int32))
    print(f"m_indices {tuple(m_indices.shape)} {m_indices.dtype} (first 4: {m_indices[:4].tolist()}, "
          f"last 4: {m_indices[-4:].tolist()})")

    candidates = []
    for w_label, w_candidate in (("b=[E,N,K] (TE layout)", w),
                                 ("b=[E,K,N] transposed", w.transpose(1, 2).contiguous())):
        for idx_label, idx_candidate in (("m_indices per row", m_indices),
                                         ("m_indices per group", torch.arange(EXPERTS, device=dev, dtype=torch.int32))):
            out = torch.empty(total, 2 * INTER, dtype=torch.bfloat16, device=dev)
            try:
                m_grouped_bf16_gemm_nt_contiguous(x, w_candidate, out, idx_candidate)
                torch.musa.synchronize()
                diff = (out.float() - y_te.float()).abs()
                rel = (diff.max() / y_te.float().abs().max()).item()
                candidates.append((w_label, idx_label, "ok", float(diff.max()), rel))
            except Exception as exc:  # noqa: BLE001
                candidates.append((w_label, idx_label, f"{type(exc).__name__}: {str(exc)[:110]}", None, None))

    for w_label, idx_label, status, max_abs, rel in candidates:
        if max_abs is None:
            print(f"  {w_label:22s} {idx_label:20s} -> {status}")
        else:
            flag = "MATCH" if rel < 2e-2 else "differs"
            print(f"  {w_label:22s} {idx_label:20s} -> max abs {max_abs:.4e}, rel {rel:.3e}  [{flag}]")


if __name__ == "__main__":
    main()
