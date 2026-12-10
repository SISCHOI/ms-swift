"""Which part of the audio tower blocks MUSA graph capture?

Capturing the whole tower's forward+backward fails with "operation not permitted when stream is
capturing". This bisects: the conv front end alone, one encoder layer's forward alone, and one layer's
forward plus backward. Knowing which piece blocks capture decides whether bucketed graph capture is
feasible at all.

    python3 test_audio_graph_bisect.py
"""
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


def try_capture(label, fn):
    """Run fn under graph capture; report whether capture and replay succeed."""
    try:
        graph = torch.musa.MUSAGraph()
        torch.musa.synchronize()
        side = torch.musa.Stream()
        side.wait_stream(torch.musa.current_stream())
        with torch.musa.stream(side):
            for _ in range(2):
                fn()
        torch.musa.current_stream().wait_stream(side)
        torch.musa.synchronize()
        with torch.musa.graph(graph):
            fn()
        torch.musa.synchronize()
        graph.replay()
        torch.musa.synchronize()
        print(f"{label:42s} capture ok, replay ok")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"{label:42s} FAILED: {type(exc).__name__}: {str(exc)[:150]}")
        return False


def main():
    model = Qwen3OmniMoeAudioEncoder._from_config(Qwen3OmniMoeAudioEncoderConfig()).to(dev).to(torch.bfloat16)
    model.train()
    torch.musa.synchronize()
    x = torch.randn(N_CHUNKS, MEL, LEN, device=dev).to(torch.bfloat16)
    feature = x.unsqueeze(1).to(model.conv2d1.weight.dtype)

    def conv_front():
        parts = []
        for chunk in feature.split(model.conv_chunksize, dim=0):
            e = F.gelu(model.conv2d1(chunk))
            e = F.gelu(model.conv2d2(e))
            e = F.gelu(model.conv2d3(e))
            parts.append(e)
        embed = torch.cat(parts, dim=0)
        b, c, f, t = embed.size()
        return model.conv_out(embed.permute(0, 3, 1, 2).contiguous().view(b, t, c * f))

    with torch.no_grad():
        embed = conv_front()
    seq = embed.detach().reshape(-1, embed.shape[-1]).requires_grad_(True)
    cu = torch.tensor([0, seq.shape[0]], dtype=torch.int32, device=dev)
    layer = model.layers[0]

    def layer_fwd():
        return layer(seq, cu, max_seqlen=seq.shape[0])

    def layer_fwd_bwd():
        out = layer(seq, cu, max_seqlen=seq.shape[0])[0]
        out.float().pow(2).sum().backward()
        return out

    try_capture("conv front (no backward)", conv_front)
    try_capture("one encoder layer forward", layer_fwd)
    try_capture("one encoder layer forward+backward", layer_fwd_bwd)
    # Isolate the attention inside the layer.
    def attn_only():
        return layer.self_attn(seq, cu, max_seqlen=seq.shape[0])
    try_capture("one layer's self_attn forward", attn_only)


if __name__ == "__main__":
    main()
