"""Audio tower: does flash-attention's branch make torch.compile viable?

Three attention implementations were already measured on this tower: eager 47.1 ms, SDPA 58.1 ms,
flash-attention-2 49.6 ms for forward+backward, so attention itself is not the lever. The earlier
compile attempt failed on the eager path's data-dependent torch.split(tensor, lengths.tolist()). The
flash-attention branch replaces that split with a single variable-length call, so compilation may now
work -- and compiling away the many small launch-bound kernels is what this tower actually needs.

    python3 test_audio_fa_compile.py
"""
import time

import torch
import torch_musa  # noqa: F401
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoder,
    Qwen3OmniMoeAudioEncoderConfig,
)

dev = torch.device("musa:0")
torch.manual_seed(0)
N_FRAMES = 7282
D_MODEL = 1280


def build(attn_impl):
    config = Qwen3OmniMoeAudioEncoderConfig()
    if attn_impl:
        config._attn_implementation = attn_impl
        config._attn_implementation_internal = attn_impl
    model = Qwen3OmniMoeAudioEncoder._from_config(config).to(dev).to(torch.bfloat16)
    model.train()
    return model


def inputs():
    # The encoder's public entry point takes input features and their lengths.
    feats = torch.randn(32, 128, 3000, device=dev).to(torch.bfloat16)
    lens = torch.full((32,), 3000, dtype=torch.int64, device=dev)
    return feats, lens


def run_model(model, feats, lens, iterations=3, tag=""):
    """Time full forward+backward; returns seconds per iteration."""
    for _ in range(1):
        out = model(input_features=feats, feature_lens=lens)
        loss = out.float().pow(2).sum()
        loss.backward()
        torch.musa.synchronize()
        model.zero_grad(set_to_none=True)
    times = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        out = model(input_features=feats, feature_lens=lens)
        loss = out.float().pow(2).sum()
        loss.backward()
        torch.musa.synchronize()
        times.append(time.perf_counter() - t0)
        model.zero_grad(set_to_none=True)
    best = min(times)
    print(f"{tag:34s} best {best * 1e3:8.2f} ms  (all {[round(t * 1e3, 2) for t in times]})")
    return best


def main():
    feats, lens = inputs()
    torch.musa.synchronize()

    eager = build(None)
    base = run_model(eager, feats, lens, tag="eager attention")
    del eager
    torch.musa.empty_cache()

    fa2 = build("flash_attention_2")
    fa2_time = run_model(fa2, feats, lens, tag="flash_attention_2")

    # Compile the transformer layers with the flash-attention branch in place.
    try:
        for layer in fa2.layers:
            layer.forward = torch.compile(layer.forward, dynamic=False)
        compiled = run_model(fa2, feats, lens, tag="flash_attention_2 + compiled layers")
        print(f"compile wins {fa2_time / compiled:.2f}x over fa2 alone, "
              f"{base / compiled:.2f}x over eager")
    except Exception as exc:  # noqa: BLE001
        print("compile with flash attention failed:", type(exc).__name__, str(exc)[:200])


if __name__ == "__main__":
    main()
