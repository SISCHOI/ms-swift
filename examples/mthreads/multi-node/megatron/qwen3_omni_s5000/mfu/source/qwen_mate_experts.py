"""Replace the expert linear operator with MATE grouped kernels while keeping TE's parameters.

Why this shape: TE keeps one parameter per expert (weight0..weightN) and computes gradients inside its
own autograd Function, which cannot be hooked. But the module's forward can be replaced: a custom
Function can read those same parameters, hand MATE a contiguous [E, N, K] view for its grouped kernels,
and return one gradient per parameter itself. Parameters, checkpoint names, DDP mapping and the
optimizer are untouched; only the arithmetic moves.

Verified offline before this module was written (test_mate_param_keep.py, same shapes as the model):
forward bit-identical to TE, input gradient bit-identical, per-expert weight gradients within bf16
reduction noise (relative 6.0e-3), stacking 192 MiB costs 0.37 ms and scattering 32 gradients 0.42 ms,
against 0.96 ms saved on wgrad and about 0.45 ms on dgrad per layer per micro-batch.

Falls back to the original forward for any module or call that does not match (dtype, bias,
non-bf16, non-contiguous input, MATE failure).

    QWEN_MATE_EXPERTS=1 (launcher knob MATE_EXPERTS=1)
"""
import os

import torch

_STATE = {"patched": 0, "calls": 0, "fallbacks": 0, "installed": False}


def _enabled():
    return os.environ.get("QWEN_MATE_EXPERTS", "0") == "1"


def _log(message):
    print(f"QWEN_MATE_EXPERTS rank {os.environ.get('RANK', '?')}: {message}", flush=True)


class _MateGroupedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, m_indices, counts, *weights):
        from mate.deep_gemm import m_grouped_bf16_gemm_nt_contiguous
        stacked = torch.stack(weights, dim=0)
        out = torch.empty(x.shape[0], stacked.shape[1], dtype=x.dtype, device=x.device)
        m_grouped_bf16_gemm_nt_contiguous(x, stacked, out, m_indices)
        ctx.save_for_backward(x, stacked, m_indices, counts)
        ctx.weight_count = len(weights)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        from mate.deep_gemm import ragged_k_moe_gemm_16bit, ragged_m_moe_gemm_16bit
        x, stacked, m_indices, counts = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        dgrad = torch.empty_like(x)
        ragged_m_moe_gemm_16bit(grad_out, stacked.transpose(1, 2).contiguous(), m_indices, dgrad)
        wgrad = torch.empty_like(stacked)
        ragged_k_moe_gemm_16bit(grad_out, x, counts, wgrad)
        return tuple([dgrad, None, None] + [wgrad[i] for i in range(ctx.weight_count)])


def _weight_list(module):
    names = sorted((n for n in dir(module) if n.startswith("weight") and n[6:].isdigit()),
                   key=lambda n: int(n[6:]))
    return [getattr(module, n) for n in names]


def _patched_forward(module, original):
    def forward(x, m_splits=None, **kwargs):
        if m_splits is None:
            return original(x, **kwargs)
        if kwargs.get("is_first_microbatch") is True:
            return original(x, m_splits, **kwargs)
        weights = _weight_list(module)
        # TE defines bias_i as empty [0] tensors when bias=False, so "is not None" is the wrong test.
        biases = [getattr(module, f"bias{i}", None) for i in range(len(weights))]
        plain_bias = getattr(module, "bias", None)

        def _real(t):
            return t is not None and t is not False and hasattr(t, "numel") and t.numel() > 0

        has_bias = any(_real(b) for b in biases) or _real(plain_bias)
        eligible = (
            x.is_contiguous()
            and x.dtype == torch.bfloat16
            and len(weights) >= 2
            and not has_bias
        )
        if not eligible:
            _STATE["fallbacks"] += 1
            if _STATE["fallbacks"] == 1:
                _log(f"fallback (ineligible): x{tuple(x.shape)} {x.dtype} contiguous={x.is_contiguous()} "
                     f"experts={len(weights)} kwargs={list(kwargs)}")
            return original(x, m_splits, **kwargs)
        try:
            device = x.device
            counts = torch.tensor(list(m_splits), dtype=torch.int32, device=device)
            m_indices = torch.repeat_interleave(
                torch.arange(counts.numel(), dtype=torch.int32, device=device), counts)
            _STATE["calls"] += 1
            if _STATE["calls"] == 1:
                _log(f"first MATE expert call: x{tuple(x.shape)} w{tuple(weights[0].shape)} "
                     f"experts {len(weights)}")
            # The caller may expect a bare tensor or a tuple (TE returns (out, bias) in some modes).
            # Learn the shape of the contract once from the original implementation.
            if not hasattr(module, "_qwen_returns_tuple"):
                probe = original(x, m_splits, **kwargs)
                module._qwen_returns_tuple = isinstance(probe, tuple)
                module._qwen_tuple_len = len(probe) if isinstance(probe, tuple) else 0
                del probe
            out = _MateGroupedFn.apply(x, m_indices, counts, *weights)
            if getattr(module, "_qwen_returns_tuple", False):
                extras = [None] * (module._qwen_tuple_len - 1)
                return tuple([out] + extras)
            return out
        except Exception as exc:  # noqa: BLE001
            _STATE["fallbacks"] += 1
            if _STATE["fallbacks"] == 1:
                _log(f"fallback to TE: {type(exc).__name__}: {str(exc)[:180]}")
            return original(x, m_splits, **kwargs)

    return forward


def _patch_trainer(trainer):
    patched = 0
    for model in getattr(trainer, "unwrapped_models", []) or []:
        for name, module in model.named_modules():
            if type(module).__name__ != "TEGroupedMLP":
                continue
            for layer_name in ("linear_fc1", "linear_fc2"):
                layer = getattr(module, layer_name, None)
                if layer is None or getattr(layer, "_qwen_mate", False):
                    continue
                if not hasattr(layer, "weight0"):
                    continue
                original = layer.forward
                layer.forward = _patched_forward(layer, original)
                layer._qwen_mate = True
                patched += 1
    _STATE["patched"] = patched
    _log(f"patched {patched} expert linear layer(s) to use MATE grouped kernels")
    return patched


def install():
    if not _enabled() or _STATE["installed"]:
        return
    try:
        import mate  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        _log(f"MATE unavailable, leaving TE in place: {type(exc).__name__}")
        return
    from swift.megatron.trainers.base import BaseMegatronTrainer

    original_train = BaseMegatronTrainer.train
    if getattr(original_train, "_qwen_mate_experts", False):
        return

    def train(self, train_dataset, val_dataset):
        if _STATE["patched"] == 0:
            _patch_trainer(self)
        return original_train(self, train_dataset, val_dataset)

    train._qwen_mate_experts = True
    BaseMegatronTrainer.train = train
    _STATE["installed"] = True
    print("QWEN_MATE_EXPERTS installed: expert linears will call MATE grouped kernels", flush=True)
