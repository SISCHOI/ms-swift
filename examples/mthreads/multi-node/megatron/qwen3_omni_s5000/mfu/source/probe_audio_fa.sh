#!/bin/bash
# Is transformers' flash-attention interface usable here, and can MATE back it?
python3 - <<'PY'
import inspect
print("== transformers flash attention availability")
try:
    from transformers.utils import is_flash_attn_2_available, is_flash_attn_greater_or_equal_2_10
    print("is_flash_attn_2_available():", is_flash_attn_2_available())
except Exception as exc:  # noqa: BLE001
    print("transformers helpers unavailable:", type(exc).__name__, str(exc)[:120])
try:
    import flash_attn
    print("flash_attn package:", flash_attn.__version__)
except Exception as exc:  # noqa: BLE001
    print("flash_attn package missing:", type(exc).__name__)

print("== the registered flash_attention_2 interface")
try:
    from transformers.modeling_flash_attention_utils import _flash_attention_forward
    sig = inspect.signature(_flash_attention_forward)
    print("_flash_attention_forward", str(sig)[:400])
    src = inspect.getsource(_flash_attention_forward)
    for token in ("flash_attn_varlen_func", "flash_attn_func", "cu_seq_lens_q", "max_length_q", "window_size", "sliding_window"):
        print(f"  {token}: {src.count(token)}")
except Exception as exc:  # noqa: BLE001
    print("interface unavailable:", type(exc).__name__, str(exc)[:160])

print("== MATE varlen signature")
try:
    import mate
    sig = inspect.signature(mate.flash_attn_varlen_func)
    print("mate.flash_attn_varlen_func", str(sig)[:400])
except Exception as exc:  # noqa: BLE001
    print("mate varlen unavailable:", type(exc).__name__, str(exc)[:160])
PY
