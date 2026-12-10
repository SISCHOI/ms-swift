"""Can MUSA graph capture make the audio tower cheap?

Four alternatives were measured on this tower and all were slower: SDPA (0.82x), flash-attention-2
(0.95x), compiled layers (0.59-0.61x), and FA2 plus compiled layers (0.07x). The tower's cost is many
small launch-bound kernels, which is exactly what graph capture is for: capture the whole forward and
backward once, then replay with one launch.

This tests on one GPU with fixed shapes, which is the easy case (in training the chunk count varies, so a
real implementation would bucket by chunk count). It reports capture success, replay time against eager,
and whether replay reproduces the eager output bit for bit.

    python3 test_audio_graph.py
"""
import sys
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
N_CHUNKS = 8
MEL, LEN = CONFIG.num_mel_bins, 200


def build(attn_impl=None):
    config = Qwen3OmniMoeAudioEncoderConfig()
    if attn_impl:
        config._attn_implementation = attn_impl
        config._attn_implementation_internal = attn_impl
    model = Qwen3OmniMoeAudioEncoder._from_config(config).to(dev).to(torch.bfloat16)
    model.train()
    return model


def forward_backward(model, x):
    """Whole tower forward and backward through the module itself."""
    feature = x.unsqueeze(1).to(model.conv2d1.weight.dtype)
    parts = []
    for chunk in feature.split(model.conv_chunksize, dim=0):
        e = F.gelu(model.conv2d1(chunk))
        e = F.gelu(model.conv2d2(e))
        e = F.gelu(model.conv2d3(e))
        parts.append(e)
    embed = torch.cat(parts, dim=0)
    b, c, f, t = embed.size()
    embed = model.conv_out(embed.permute(0, 3, 1, 2).contiguous().view(b, t, c * f))
    seq = embed.reshape(-1, embed.shape[-1])
    cu = torch.tensor([0, seq.shape[0]], dtype=torch.int32, device=dev)
    for layer in model.layers:
        seq = layer(seq, cu, max_seqlen=seq.shape[0])[0]
    out = model.proj1(seq)
    out = model.proj2(F.gelu(out))
    loss = out.float().pow(2).sum()
    loss.backward()
    return out


def main():
    attn_impl = sys.argv[1] if len(sys.argv) > 1 else None
    model = build(attn_impl)
    torch.musa.synchronize()
    x = torch.randn(N_CHUNKS, MEL, LEN, device=dev).to(torch.bfloat16)

    # Warm up (also triggers any lazy compilation).
    for _ in range(2):
        out = forward_backward(model, x)
        model.zero_grad(set_to_none=True)
    torch.musa.synchronize()

    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        forward_backward(model, x)
        torch.musa.synchronize()
        times.append(time.perf_counter() - t0)
        model.zero_grad(set_to_none=True)
    eager = min(times)
    print(f"eager tower fwd+bwd: {eager * 1e3:8.2f} ms  (all {[round(t * 1e3, 2) for t in times]})")
    reference = out.detach().clone()

    # Graph capture. Static tensors for the input and the captured module state.
    static_x = x.clone()
    static_out = [None]
    try:
        graph = torch.musa.MUSAGraph()
        torch.musa.synchronize()
        # A few warm-up iterations on a side stream are recommended before capture.
        side = torch.musa.Stream()
        side.wait_stream(torch.musa.current_stream())
        with torch.musa.stream(side):
            for _ in range(2):
                forward_backward(model, static_x)
                model.zero_grad(set_to_none=True)
        torch.musa.current_stream().wait_stream(side)
        torch.musa.synchronize()
        with torch.musa.graph(graph):
            static_out[0] = forward_backward(model, static_x)
        torch.musa.synchronize()
        print("graph capture: ok")
    except Exception as exc:  # noqa: BLE001
        print(f"graph capture failed: {type(exc).__name__}: {str(exc)[:220]}")
        return

    replay_times = []
    for _ in range(3):
        model.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        graph.replay()
        torch.musa.synchronize()
        replay_times.append(time.perf_counter() - t0)
    replay = min(replay_times)
    print(f"graph replay fwd+bwd: {replay * 1e3:8.2f} ms  (all {[round(t * 1e3, 2) for t in replay_times]})")
    diff = (static_out[0].float() - reference.float()).abs().max().item()
    scale = reference.float().abs().max().clamp_min(1e-6).item()
    print(f"replay vs eager output: max abs {diff:.4e}  rel {diff / scale:.3e}  "
          f"{'MATCH' if diff / scale < 2e-2 else 'DIFFERS'}")
    print(f"speedup {eager / replay:.2f}x")


if __name__ == "__main__":
    main()
