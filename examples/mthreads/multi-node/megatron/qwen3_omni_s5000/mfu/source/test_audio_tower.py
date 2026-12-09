"""Where does the audio tower's 4.7 s per step go: the conv front end or the 32 encoder layers?

The tower is a 3x Conv2d front end (stride 2 each, chunked by conv_chunksize) followed by 32
transformer layers at d_model 1280 and 20 heads, then a small projection head. The R74 report's audio
items are all front-end work (conv chunking, channels-last, fused GELU), worth 2.9% there; if the
layers dominate here instead, those items cannot recover the 6.4% the tower costs on this stack.

This builds the real module from the HF config, runs forward+backward on a representative chunk count,
and times the front end and the layer stack separately.

    python3 test_audio_tower.py
"""
import time

import torch
import torch.nn.functional as F
import torch_musa  # noqa: F401
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoderConfig,
)
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder

dev = torch.device("musa:0")
torch.manual_seed(0)
CONFIG = Qwen3OmniMoeAudioEncoderConfig()
N_CHUNKS = 8          # chunks per micro-batch (fixture has roughly tens of audio chunks per sample)
MEL, LEN = CONFIG.num_mel_bins, 200


def build(attn_impl=None):
    config = Qwen3OmniMoeAudioEncoderConfig()
    if attn_impl:
        config._attn_implementation = attn_impl
        config._attn_implementation_internal = attn_impl
    model = Qwen3OmniMoeAudioEncoder._from_config(config).to(dev).to(torch.bfloat16)
    model.train()
    return model


def forward_parts(model, x, split=True):
    """Mirror forward() but keep the front end and the layer stack separately timed."""
    feature = x.unsqueeze(1).to(model.conv2d1.weight.dtype)          # [chunks, 1, mel, time]
    t0 = time.perf_counter()
    parts = []
    for chunk in feature.split(model.conv_chunksize, dim=0):
        e = F.gelu(model.conv2d1(chunk))
        e = F.gelu(model.conv2d2(e))
        e = F.gelu(model.conv2d3(e))
        parts.append(e)
    embed = torch.cat(parts, dim=0)
    b, c, f, t = embed.size()
    embed = model.conv_out(embed.permute(0, 3, 1, 2).contiguous().view(b, t, c * f))
    torch.musa.synchronize()
    t_front = time.perf_counter() - t0

    seq = embed.reshape(-1, embed.shape[-1])
    t0 = time.perf_counter()
    cu = torch.tensor([0, seq.shape[0]], dtype=torch.int32, device=dev)
    for layer in model.layers:
        seq = layer(seq, cu, max_seqlen=seq.shape[0])[0]
    torch.musa.synchronize()
    t_layers = time.perf_counter() - t0

    t0 = time.perf_counter()
    out = model.proj2(model.act(model.proj1(model.ln_post(seq))))
    torch.musa.synchronize()
    t_head = time.perf_counter() - t0
    return out, t_front, t_layers, t_head


def run_layers(model, seq, compiled=False):
    cu = torch.tensor([0, seq.shape[0]], dtype=torch.int32, device=seq.device)
    max_len = seq.shape[0]
    if compiled:
        def body(x):
            for layer in model.layers:
                x = layer(x, cu, max_seqlen=max_len)[0]
            return x
        return torch.compile(body, dynamic=False)(seq)
    for layer in model.layers:
        seq = layer(seq, cu, max_seqlen=max_len)[0]
    return seq


def main():
    model = build()
    x = torch.randn(N_CHUNKS, MEL, LEN, device=dev)
    torch.musa.synchronize()
    print(f"config: d_model={CONFIG.d_model} layers={CONFIG.encoder_layers} heads="
          f"{CONFIG.encoder_attention_heads} conv_chunksize={CONFIG.conv_chunksize} "
          f"downsample={CONFIG.downsample_hidden_size}")

    out, tf, tl, th = forward_parts(model, x)
    loss = out.float().pow(2).sum()
    t0 = time.perf_counter()
    loss.backward()
    torch.musa.synchronize()
    t_bwd = time.perf_counter() - t0
    print(f"first pass (incl. warmup): front {tf * 1e3:.1f} ms, layers {tl * 1e3:.1f} ms, "
          f"head {th * 1e3:.1f} ms, backward {t_bwd * 1e3:.1f} ms")

    model.zero_grad(set_to_none=True)
    torch.musa.synchronize()
    iters = 3
    tot = {"front": 0.0, "layers": 0.0, "head": 0.0, "bwd": 0.0}
    for _ in range(iters):
        out, tf, tl, th = forward_parts(model, x)
        loss = out.float().pow(2).sum()
        t0 = time.perf_counter()
        loss.backward()
        torch.musa.synchronize()
        tot["bwd"] += time.perf_counter() - t0
        tot["front"] += tf
        tot["layers"] += tl
        tot["head"] += th
        model.zero_grad(set_to_none=True)
    for key, value in tot.items():
        print(f"{key:7s} {value / iters * 1e3:8.2f} ms")
    total = sum(tot.values()) / iters
    print(f"total   {total * 1e3:8.2f} ms  (front {100 * tot['front'] / sum(tot.values()):.0f}%, "
          f"layers {100 * tot['layers'] / sum(tot.values()):.0f}%, "
          f"bwd {100 * tot['bwd'] / sum(tot.values()):.0f}%)")

    # Now the layers only: eager vs compiled, forward+backward, same input.
    seq = torch.randn(512, CONFIG.d_model, device=dev, dtype=torch.bfloat16).requires_grad_()
    def timed_layers(compiled, iters=3):
        run_layers(model, seq, compiled)                     # warm up / compile
        loss = run_layers(model, seq, compiled).float().pow(2).sum()
        loss.backward()
        torch.musa.synchronize()
        model.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        for _ in range(iters):
            loss = run_layers(model, seq, compiled).float().pow(2).sum()
            loss.backward()
            model.zero_grad(set_to_none=True)
        torch.musa.synchronize()
        return (time.perf_counter() - t0) / iters
    eager = timed_layers(False)
    compiled = timed_layers(True)
    print(f"layers fwd+bwd: eager {eager * 1e3:.2f} ms, compiled {compiled * 1e3:.2f} ms, "
          f"speedup {eager / compiled:.2f}x")

    # Attention implementation: the encoder declares _supports_sdpa; the eager path splits Q/K/V with
    # a data-dependent list, which also blocks compilation. Compare the whole tower under SDPA.
    for impl in ("flash_attention_2",):
        try:
            model_sdpa = build(impl)
            print(f"attn_impl={impl} built, effective={getattr(model_sdpa.config, '_attn_implementation', '?')}")
            out, tf, tl, th = forward_parts(model_sdpa, x)
            loss = out.float().pow(2).sum()
            t0 = time.perf_counter()
            loss.backward()
            torch.musa.synchronize()
            t_bwd = time.perf_counter() - t0
            model_sdpa.zero_grad(set_to_none=True)
            tot_sdpa = {"front": 0.0, "layers": 0.0, "head": 0.0, "bwd": 0.0}
            for _ in range(3):
                out, tf, tl, th = forward_parts(model_sdpa, x)
                loss = out.float().pow(2).sum()
                t0 = time.perf_counter()
                loss.backward()
                torch.musa.synchronize()
                tot_sdpa["bwd"] += time.perf_counter() - t0
                tot_sdpa["front"] += tf
                tot_sdpa["layers"] += tl
                tot_sdpa["head"] += th
                model_sdpa.zero_grad(set_to_none=True)
            total_sdpa = sum(tot_sdpa.values()) / 3
            print(f"attn_impl={impl} total fwd+bwd {total_sdpa * 1e3:.2f} ms "
                  f"vs eager {total * 1e3:.2f} ms -> {total / total_sdpa:.2f}x")

            # The flash branch replaces the data-dependent torch.split that blocked compilation, so try
            # compiling the layer stack on top of it.
            if impl == "flash_attention_2":
                try:
                    for layer in model_sdpa.layers:
                        layer.forward = torch.compile(layer.forward, dynamic=False)
                    tot_c = {"front": 0.0, "layers": 0.0, "head": 0.0, "bwd": 0.0}
                    torch.musa.synchronize()
                    for _ in range(3):
                        out, tf, tl, th = forward_parts(model_sdpa, x)
                        loss = out.float().pow(2).sum()
                        t0 = time.perf_counter()
                        loss.backward()
                        torch.musa.synchronize()
                        tot_c["bwd"] += time.perf_counter() - t0
                        tot_c["front"] += tf
                        tot_c["layers"] += tl
                        tot_c["head"] += th
                        model_sdpa.zero_grad(set_to_none=True)
                    total_c = sum(tot_c.values()) / 3
                    print(f"attn_impl={impl} + compiled layers total {total_c * 1e3:.2f} ms "
                          f"vs eager {total * 1e3:.2f} ms -> {total / total_c:.2f}x")
                except Exception as exc:  # noqa: BLE001
                    print(f"compile after {impl} failed: {type(exc).__name__}: {str(exc)[:160]}")
            del model_sdpa
            torch.musa.empty_cache()
        except Exception as exc:  # noqa: BLE001
            print(f"attn_impl={impl} failed: {type(exc).__name__}: {str(exc)[:200]}")


if __name__ == "__main__":
    main()
