"""Size the MATE grouped-GEMM opportunity for the expert gradients.

The report's MATE items replace the per-expert gradient GEMMs with grouped kernels (wgrad = ragged K,
dgrad = ragged M). This measures the two against a plain per-expert loop at this model's shapes, on
this stack, before any integration work:

  per rank: 32 local experts (EP4 of 128), about 2048 rows each (8192 tokens x topk 8 / 32 ranks-worth)
  expert MLP: hidden 2048, moe intermediate 768, bf16

    python3 test_mate_grouped.py
"""
import time

import torch
import torch_musa  # noqa: F401

HIDDEN, INTER, EXPERTS, ROWS = 2048, 768, 32, 2048
dev = torch.device("musa:0")
torch.manual_seed(0)


def make_inputs():
    x = [(torch.randn(ROWS, HIDDEN, device=dev) * 0.5).to(torch.bfloat16) for _ in range(EXPERTS)]
    dy = [(torch.randn(ROWS, INTER, device=dev) * 0.5).to(torch.bfloat16) for _ in range(EXPERTS)]
    w1 = [(torch.randn(INTER, HIDDEN, device=dev) * 0.02).to(torch.bfloat16) for _ in range(EXPERTS)]
    return x, dy, w1


def loop_wgrad(x, dy, w1):
    grads = [torch.bmm(xi.t().unsqueeze(0), dyi.unsqueeze(0)).squeeze(0) for xi, dyi in zip(x, dy)]
    return grads


def loop_dgrad(x, dy, w1):
    outs = [torch.bmm(dyi.unsqueeze(0), wi.unsqueeze(0)).squeeze(0) for dyi, wi in zip(dy, w1)]
    return outs


def timeit(fn, name, iters=3):
    fn()                                   # warm up
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.musa.synchronize()
    dt = (time.perf_counter() - t0) / iters
    print(f"{name:28s} {dt * 1e3:8.3f} ms")
    return dt


def main():
    x, dy, w1 = make_inputs()
    torch.musa.synchronize()
    print(f"shapes: {EXPERTS} local experts x {ROWS} rows, hidden {HIDDEN}, inter {INTER}, bf16")

    base_w = timeit(lambda: loop_wgrad(x, dy, w1), "per-expert loop: wgrad")
    base_d = timeit(lambda: loop_dgrad(x, dy, w1), "per-expert loop: dgrad")

    # --- MATE grouped variants -------------------------------------------------
    try:
        from mate.deep_gemm import ragged_k_moe_gemm_16bit, ragged_m_moe_gemm_16bit
    except Exception as exc:  # noqa: BLE001
        print("MATE ragged gemm unavailable:", type(exc).__name__, str(exc)[:160])
        return

    # Pack the expert rows into one contiguous tensor plus a token-count table.
    x_cat = torch.cat(x, dim=0)            # [E*ROWS, HIDDEN]
    dy_cat = torch.cat(dy, dim=0)          # [E*ROWS, INTER]
    counts = torch.full((EXPERTS,), ROWS, dtype=torch.int32, device=dev)
    print(f"packed: x {tuple(x_cat.shape)} dy {tuple(dy_cat.shape)} counts {tuple(counts.shape)}")

    def mate_wgrad():
        # wgrad per expert: [INTER, HIDDEN] = dy_e^T [ROWS, INTER] @ x_e [ROWS, HIDDEN], K = rows
        out = torch.empty(EXPERTS, INTER, HIDDEN, dtype=torch.bfloat16, device=dev)
        try:
            ragged_k_moe_gemm_16bit(dy_cat, x_cat, counts, out)
            return out
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"ragged_k signature mismatch: {type(exc).__name__}: {str(exc)[:160]}")

    def mate_dgrad():
        # dgrad per expert: [E*ROWS, HIDDEN] = dy_e [ROWS, INTER] @ w1_e [INTER, HIDDEN], M = rows.
        # MATE wants b as a 3D stack [E, INTER, HIDDEN].
        out = torch.empty(EXPERTS * ROWS, HIDDEN, dtype=torch.bfloat16, device=dev)
        # Try the plausible layouts: b as [E, K, N] and as [E, N, K] (transposed).
        errors = []
        for label, w_stack in (("b=[E,K,N]", torch.stack(w1, dim=0)),
                               ("b=[E,N,K]", torch.stack([w.t() for w in w1], dim=0))):
            try:
                ragged_m_moe_gemm_16bit(dy_cat, w_stack, counts, out)
                print(f"ragged_m layout that works: {label}")
                return out
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{label}: {str(exc)[:110]}")
        raise RuntimeError(" | ".join(errors))

    for name, fn, base in (("MATE ragged_k: wgrad", mate_wgrad, base_w),
                           ("MATE ragged_m: dgrad", mate_dgrad, base_d)):
        try:
            timeit(fn, name)
            print(f"{name} wired, but compare against the loop numbers above")
        except Exception as exc:  # noqa: BLE001
            print(f"{name} not usable directly: {exc}")


if __name__ == "__main__":
    main()
