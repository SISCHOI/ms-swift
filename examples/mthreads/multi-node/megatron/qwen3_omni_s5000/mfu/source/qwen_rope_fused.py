"""Fuse the rope arithmetic with torch.compile.

What the stock path does per layer, per micro-batch (`_apply_rotary_pos_emb_bshd`):
  cos_ = cos(freqs); sin_ = sin(freqs); t = t*cos_ + rotate_half(t)*sin_
where rotate_half chunks the last dimension and concatenates (-x2, x1). That materialises the trig
result, the rolled half and the sum separately, for Q and again for K, 18-30 times per micro-batch.

Measured on one GPU with this model's shapes (8192 tokens, 32 query heads and 4 key-value heads at
width 128, bf16, forward+backward): eager 2.956 ms, a hand-written paired torch version 2.897 ms
(1.02x, no gain -- the op count is the same), torch.compile over the paired form 1.926 ms (1.54x).
So the win comes from compilation, not from restructuring by hand.

This patch replaces `_apply_rotary_pos_emb_bshd` with a compiled version for the common case
(non-MLA interleaving, mscale 1.0, rotation covering the whole last dimension) and falls back to the
stock function otherwise. Note that torch.compile may reorder the multiply-add into a fused
operation, so the output is not guaranteed bit-identical to the stock path; the first-step loss is
compared against a control run to size that.

    QWEN_ROPE_FUSED=1 (launcher knob ROPE_FUSED=1)
"""
import os

import torch

_STATE = {"installed": False, "calls": 0, "fallbacks": 0}


def _enabled():
    return os.environ.get("QWEN_ROPE_FUSED", "0") == "1"


def _fast(t, freqs, mscale):
    """Rotation for the non-interleaved case, written as one fused pass."""
    rot_dim = freqs.shape[-1]
    t_rot = t[..., :rot_dim]
    t_pass = t[..., rot_dim:]
    cos_ = (torch.cos(freqs) * mscale).to(t.dtype)
    sin_ = (torch.sin(freqs) * mscale).to(t.dtype)
    x1, x2 = torch.chunk(t_rot, 2, dim=-1)
    c1, c2 = torch.chunk(cos_, 2, dim=-1)
    s1, s2 = torch.chunk(sin_, 2, dim=-1)
    out = torch.cat((x1 * c1 - x2 * s1, x2 * c2 + x1 * s2), dim=-1)
    if t_pass.shape[-1]:
        return torch.cat((out, t_pass), dim=-1)
    return out


def install():
    if not _enabled() or _STATE["installed"]:
        return
    from megatron.core.models.common.embeddings import rope_utils as ru

    original = ru._apply_rotary_pos_emb_bshd
    compiled = torch.compile(_fast, dynamic=False)

    def bshd(t, freqs, rotary_interleaved=False, mla_rotary_interleaved=False, mscale=1.0,
             multi_latent_attention=None):
        if multi_latent_attention is not None:
            mla_rotary_interleaved = multi_latent_attention
        eligible = (
            not rotary_interleaved
            and not mla_rotary_interleaved
            and mscale == 1.0
            and t.dim() >= 2
            and freqs.dim() >= 2
            and t.is_contiguous()
            and freqs.shape[-1] <= t.shape[-1]
            and t.dtype == torch.bfloat16
        )
        if not eligible:
            _STATE["fallbacks"] += 1
            return original(t, freqs, rotary_interleaved=rotary_interleaved,
                            mla_rotary_interleaved=mla_rotary_interleaved, mscale=mscale)
        _STATE["calls"] += 1
        if _STATE["calls"] == 1:
            print(f"QWEN_ROPE_FUSED active: t{tuple(t.shape)} freqs{tuple(freqs.shape)} "
                  f"{t.dtype}", flush=True)
        return compiled(t, freqs, mscale)

    ru._apply_rotary_pos_emb_bshd = bshd
    _STATE["installed"] = True
    print("QWEN_ROPE_FUSED installed: _apply_rotary_pos_emb_bshd is compiled", flush=True)
