"""Use memory-efficient SDPA on Windows builds without FlashAttention.

PyTorch 2.6 falls back to the quadratic math path with implicit GQA on
these builds. Explicit KV head repetition preserves the attention formula
and allows the standard fused scaled-dot-product attention kernel instead.
"""
import torch
from torch.nn import functional as F


def explicit_sdpa(module, query, key, value, attention_mask, dropout=0., scaling=None, is_causal=None, **kw):
    groups = query.shape[1] // key.shape[1]
    if groups > 1:
        key = key.repeat_interleave(groups, 1)
        value = value.repeat_interleave(groups, 1)
    causal = getattr(module, 'is_causal', True) if is_causal is None else is_causal
    causal = bool(causal and query.shape[2] > 1 and attention_mask is None)
    result = F.scaled_dot_product_attention(query, key, value, attn_mask=attention_mask,
                                            dropout_p=dropout, scale=scaling, is_causal=causal)
    return result.transpose(1, 2).contiguous(), None


def enable(lm):
    if torch.backends.cuda.is_flash_attention_available():
        return 'sdpa'
    from transformers.modeling_utils import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
    name = 'cp32_explicit_kv'
    AttentionInterface.register(name, explicit_sdpa)
    AttentionMaskInterface.register(name, sdpa_mask)
    lm.config._attn_implementation = name
    assert all(layer.self_attn.config._attn_implementation == name for layer in lm.layers)
    return name
