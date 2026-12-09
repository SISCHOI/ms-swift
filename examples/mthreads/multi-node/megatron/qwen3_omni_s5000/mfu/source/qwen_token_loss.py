"""Project only the supervised positions to the vocabulary, and compute the loss there.

A packed sequence of 8,192 positions carries a label at roughly 907 of them in this fixture, yet the
stock path runs the [2048 -> 152,064] output layer over all 8,192 rows and materialises
[8192, 152064] bf16 logits (2.32 GiB). Measured on one GPU with the real shapes: forward+backward
69.9 ms and 13.2 GiB peak become 9.9 ms and 2.6 GiB, with the loss bit-identical and the gradient
identical to 5e-7 (zero at unsupervised rows), because the gradient a non-supervised row receives is
zero anyway.

The patch replaces the tail of mcore_bridge's `GPTModel._postprocess` for the training, labels-given,
causal-LM, TP=1, CP=1, no-MTP, unpacked case: gather the supervised rows on the GPU (nonzero, no
host sync), project those, per-token cross entropy, then scatter the per-position loss back into the
[s, b] tensor the trainer expects, so autograd only propagates to the rows that were projected.

Falls back to the stock path whenever anything does not match, and on any exception.

    QWEN_TOKEN_LOSS=1 in the training environment (launcher knob TOKEN_LOSS=1).
"""
import os
import time

import torch
import torch.nn.functional as F

_STATE = {"warned": False, "reported": False}


def _enabled():
    return os.environ.get("QWEN_TOKEN_LOSS", "0") == "1"


def _eligible(model, hidden_states, labels, packed_seq_params, inference_context, loss_mask):
    cfg = model.config
    if labels is None or hidden_states is None or hidden_states.dim() != 3:
        return False
    if not model.training or not getattr(model, "post_process", False):
        return False
    if getattr(cfg, "task_type", None) != "causal_lm":
        return False
    if getattr(model, "mtp_process", False):
        return False
    if getattr(cfg, "context_parallel_size", 1) != 1:
        return False
    if getattr(cfg, "tensor_model_parallel_size", 1) != 1:
        return False
    if packed_seq_params is not None or inference_context is not None:
        return False
    return hidden_states.shape[0] * hidden_states.shape[1] == labels.numel()


def _selected_loss(model, hidden_states, labels, loss_mask, runtime_gather_output):
    t_start = time.perf_counter()
    s, b, h = hidden_states.shape
    labels_t = labels.transpose(0, 1).contiguous()               # [s, b]
    mask = labels_t != -100
    if loss_mask is not None:
        mask = mask & loss_mask.to(torch.bool).transpose(0, 1).contiguous().view(s, b)
    flat_mask = mask.view(-1)
    idx = flat_mask.nonzero(as_tuple=False).squeeze(1)           # device side, no host sync
    weight = None
    if model.share_embeddings_and_output_weights:
        weight = model.shared_embedding_or_output_weight()
    hidden_flat = hidden_states.reshape(-1, h)
    hidden_sel = hidden_flat.index_select(0, idx)               # [n, h]
    logits_sel = model._forward_output_layer(
        hidden_sel.unsqueeze(1), weight=weight, runtime_gather_output=runtime_gather_output)  # [n, 1, v]
    vocab = logits_sel.shape[-1]
    labels_sel = labels_t.reshape(-1).index_select(0, idx)
    ce = F.cross_entropy(logits_sel.reshape(-1, vocab).float(), labels_sel, reduction="none")
    per_token = torch.zeros(labels_t.numel(), dtype=ce.dtype, device=ce.device).index_put((idx,), ce)
    # Report from whichever rank actually takes this path: rank 0 is the first pipeline stage and
    # never computes the loss, so a RANK==0 condition prints nothing. Time the first few calls
    # (with a synchronise, diagnosis only) so a slowdown here is attributable instead of guessed at.
    _STATE["calls"] = _STATE.get("calls", 0) + 1
    if not _STATE["reported"]:
        _STATE["reported"] = True
        print(f"QWEN_TOKEN_LOSS active on rank {os.environ.get('RANK')}: {int(idx.numel())} of "
              f"{labels_t.numel()} positions projected (vocab {vocab}); loss scattered to "
              f"{tuple(labels_t.shape)}", flush=True)
    if _STATE["calls"] <= 3:
        torch.musa.synchronize()
        print(f"QWEN_TOKEN_LOSS call {_STATE['calls']}: {(time.perf_counter() - t_start) * 1e3:.1f} ms "
              f"({int(idx.numel())} rows)", flush=True)
    # Orientation matters: the trainer multiplies this tensor by (labels != -100) elementwise and
    # divides by the mask sum. The stock path returns [b, s] (that is what makes the control report
    # 0.437); returning [s, b] silently turns the product into an outer product and multiplies the
    # loss by the number of supervised positions (observed: 396.5 = 907 x 0.437 in r293/r289).
    return per_token.view(s, b).transpose(0, 1).contiguous().view(labels.shape)


def install():
    if not _enabled():
        return
    from mcore_bridge.model import gpt_model as gm

    original = gm.GPTModel._postprocess
    if getattr(original, "_qwen_token_loss", False):
        return

    def postprocess(self, *args, **kwargs):
        hidden_states = kwargs.get("hidden_states")
        labels = kwargs.get("labels")
        if _eligible(self, hidden_states, labels, kwargs.get("packed_seq_params"),
                     kwargs.get("inference_context"), kwargs.get("loss_mask")):
            try:
                return _selected_loss(self, hidden_states, labels, kwargs.get("loss_mask"),
                                      kwargs.get("runtime_gather_output"))
            except Exception as exc:  # noqa: BLE001
                if not _STATE["warned"]:
                    _STATE["warned"] = True
                    print(f"QWEN_TOKEN_LOSS fell back to the stock loss path: {type(exc).__name__}: "
                          f"{str(exc)[:200]}", flush=True)
        return original(self, *args, **kwargs)

    postprocess._qwen_token_loss = True
    gm.GPTModel._postprocess = postprocess
    print("QWEN_TOKEN_LOSS installed: output layer runs on supervised positions only", flush=True)
