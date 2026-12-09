"""Only project the supervised positions to the vocabulary: is it numerically the same, and what
does it save?

Context: a packed sequence has 8,192 positions but roughly 907 of them carry a label in this
fixture. The output layer is a [2048 -> 152,064] linear, so the full-vocabulary path materialises
[8192, 152064] bf16 logits (2.5 GB) and runs a GEMM over all of them, while the loss only reads the
supervised rows.

This probe compares, on one GPU with the real shapes:
  baseline : logits = hidden @ W^T (all 8,192 rows), CE over the supervised rows
  selected : gather the supervised rows (GPU nonzero, no host sync), project only those, CE, then
             scatter the per-position loss back into [s, b] with index_put so autograd sends the
             gradient only to the rows that were projected.
Checks: identical loss and identical gradient on hidden (zeros at unsupervised rows in both), then
timings and peak memory for forward+backward.

    python3 test_token_loss.py
"""
import time

import torch
import torch.nn.functional as F
import torch_musa  # noqa: F401

dev = torch.device("musa:0")
H, V, S, B = 2048, 152064, 8192, 1
SUPERVISED = 907
torch.manual_seed(0)


def make_inputs():
    hidden = (torch.randn(S, B, H, device=dev) * 0.5).to(torch.bfloat16).requires_grad_()
    weight = (torch.randn(V, H, device=dev) * 0.02).to(torch.bfloat16).requires_grad_()
    labels = torch.full((B, S), -100, dtype=torch.long, device=dev)
    pos = torch.randperm(S, device=dev)[:SUPERVISED]
    labels[0, pos] = torch.randint(0, V, (SUPERVISED,), device=dev)
    return hidden, weight, labels


def baseline(hidden, weight, labels):
    logits = F.linear(hidden, weight)                      # [S, B, V]
    lt = labels.transpose(0, 1).contiguous()               # [S, B]
    flat_logits = logits.reshape(-1, V)
    flat_labels = lt.reshape(-1)
    loss = F.cross_entropy(flat_logits.float(), flat_labels, ignore_index=-100, reduction="mean")
    return loss, logits


def selected(hidden, weight, labels):
    lt = labels.transpose(0, 1).contiguous()               # [S, B]
    mask = (lt != -100).reshape(-1)
    idx = mask.nonzero(as_tuple=False).squeeze(1)          # GPU, no host sync
    h = hidden.reshape(-1, hidden.shape[-1]).index_select(0, idx)      # [n, H]
    logits_sel = F.linear(h, weight)                       # [n, V]
    labels_sel = lt.reshape(-1).index_select(0, idx)
    ce = F.cross_entropy(logits_sel.float(), labels_sel, reduction="none")   # [n]
    total = lt.numel()
    sparse = torch.zeros(total, dtype=ce.dtype, device=ce.device)
    sparse = sparse.index_put((idx,), ce)
    loss = sparse.sum() / mask.sum()
    return loss, logits_sel


def main():
    hidden, weight, labels = make_inputs()
    torch.musa.synchronize()

    loss_ref, logits_ref = baseline(hidden, weight, labels)
    loss_ref.backward()
    grad_ref = hidden.grad.detach().clone()
    print(f"baseline: loss {float(loss_ref):.6f}  logits {tuple(logits_ref.shape)} "
          f"{logits_ref.dtype} ({logits_ref.numel() * logits_ref.element_size() / 2**30:.2f} GiB)")
    hidden.grad = None
    del logits_ref
    torch.musa.empty_cache()

    loss_sel, logits_sel = selected(hidden, weight, labels)
    loss_sel.backward()
    grad_sel = hidden.grad.detach().clone()
    hidden.grad = None
    print(f"selected: loss {float(loss_sel):.6f}  logits {tuple(logits_sel.shape)} "
          f"{logits_sel.dtype} ({logits_sel.numel() * logits_sel.element_size() / 2**20:.0f} MiB)")
    dloss = abs(float(loss_ref) - float(loss_sel))
    dgrad = (grad_ref.float() - grad_sel.float()).abs().max()
    unsup = (labels.transpose(0, 1).reshape(-1) == -100)
    nz_unsup = float(grad_sel.reshape(-1, H)[unsup].float().abs().max()) if unsup.any() else 0.0
    print(f"loss abs diff {dloss:.3e}  grad max abs diff {dgrad:.3e}  "
          f"unsupervised rows grad max {nz_unsup:.3e}")
    del logits_sel
    torch.musa.empty_cache()

    def timeit(fn, name, iters=3):
        fn()                                    # warm up (kernel load, allocator warm)
        torch.musa.synchronize()
        torch.musa.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(iters):
            out = fn()
            torch.musa.synchronize()
            out[0].backward()
            hidden.grad = None
            del out
        torch.musa.synchronize()
        dt = (time.perf_counter() - t0) / iters
        peak = torch.musa.max_memory_allocated() / 2**20
        print(f"{name:9s} fwd+bwd {dt * 1e3:8.1f} ms   peak allocated {peak:8.0f} MiB")
        return dt

    tb = timeit(lambda: baseline(hidden, weight, labels), "baseline")
    ts = timeit(lambda: selected(hidden, weight, labels), "selected")
    print(f"speedup {tb / ts:.2f}x, saving {(tb - ts) * 1e3:.1f} ms per micro-batch")


if __name__ == "__main__":
    main()
