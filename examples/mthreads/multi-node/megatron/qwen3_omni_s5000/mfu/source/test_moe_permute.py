"""Can compiling the MoE permute/unpermute pair pay off?

With EP4 and topk routing, each layer spreads tokens to experts (permute) and gathers them back while
applying the routing weight (unpermute with probs). Both are pure tensor ops over
[tokens x topk, hidden] = [8192 x 8, 2048] bf16, i.e. about 268 MiB read and 32 MiB written each way,
so they are cheap per call but run 18-30 times per micro-batch. They are also exactly the kind of
op sequence torch.compile handles without graph breaks -- unlike the audio attention tried last round.

    python3 test_moe_permute.py
"""
import time

import torch
import torch_musa  # noqa: F401

TOKENS, TOPK, HIDDEN, EXPERTS = 8192, 8, 2048, 32
dev = torch.device("musa:0")
torch.manual_seed(0)


def permute(tokens, indices):
    """tokens [s, h], indices [s*topk] (expert-sorted row ids into tokens) -> [s*topk, h]."""
    return tokens.index_select(0, indices // TOPK)


def unpermute(permuted, probs, indices, scale=1.0):
    """Expert-sorted rows back to token order, routing weights applied, summed over topk."""
    rows = permuted.to(torch.float32) * probs.reshape(-1, 1)
    out = torch.zeros(TOKENS, HIDDEN, dtype=torch.float32, device=permuted.device)
    out.index_add_(0, indices // TOPK, rows)
    return (out * scale).to(permuted.dtype)


def main():
    tokens = (torch.randn(TOKENS, HIDDEN, device=dev) * 0.5).to(torch.bfloat16).requires_grad_()
    probs = torch.rand(TOKENS * TOPK, device=dev, dtype=torch.bfloat16)
    expert_of_row = torch.randint(0, EXPERTS, (TOKENS * TOPK,), device=dev)
    order = torch.argsort(expert_of_row)
    indices = order  # expert-sorted row ids

    def fwd_bwd(fn_permute, fn_unpermute):
        p = fn_permute(tokens, indices)
        p = p * 1.0
        out = fn_unpermute(p, probs, indices)
        loss = out.float().pow(2).sum()
        loss.backward()
        grad = tokens.grad
        tokens.grad = None
        return out.detach(), grad

    def timeit(label, fn_permute, fn_unpermute, iters=5):
        fwd_bwd(fn_permute, fn_unpermute)             # warm up / compile
        torch.musa.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fwd_bwd(fn_permute, fn_unpermute)
        torch.musa.synchronize()
        dt = (time.perf_counter() - t0) / iters
        print(f"{label:22s} fwd+bwd {dt * 1e3:8.3f} ms")
        return dt

    torch.musa.synchronize()
    eager = timeit("eager", permute, unpermute)
    compiled = timeit("torch.compile", torch.compile(permute), torch.compile(unpermute))
    print(f"speedup {eager / compiled:.2f}x  (per layer per micro-batch; x18 layers x64 micro-batches "
          f"= {18 * 64 * eager * 1e3:.2f} s vs {18 * 64 * compiled * 1e3:.2f} s on the first stage)")


if __name__ == "__main__":
    main()
