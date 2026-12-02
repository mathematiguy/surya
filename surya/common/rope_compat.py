"""RoPE initialisation that works under transformers 4 and 5.

transformers 5 removed the "default" entry of ROPE_INIT_FUNCTIONS (each model computes plain RoPE
itself). `rope_init_fn(rope_type)` returns transformers' function when it has one, and otherwise
(rope_type "default") transformers 4.57's _compute_default_rope_parameters (copied; the arange is created on the target
device), so the frequencies are identical under both versions.
"""
from typing import Optional

import torch
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS


def _compute_default_rope_parameters(config=None, device: Optional["torch.device"] = None,
                                     seq_len: Optional[int] = None) -> tuple["torch.Tensor", float]:
    base = config.rope_theta
    partial_rotary_factor = getattr(config, "partial_rotary_factor", 1.0)
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    dim = int(head_dim * partial_rotary_factor)
    attention_factor = 1.0  # Unused in this type of RoPE
    # arange created on the target device directly (transformers 5 builds models inside a meta-device
    # context, from which a tensor cannot be copied); the same integers, so the same frequencies
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64, device=device or "cpu").to(dtype=torch.float) / dim))
    return inv_freq, attention_factor


def rope_init_fn(rope_type):
    if rope_type in ROPE_INIT_FUNCTIONS:
        return ROPE_INIT_FUNCTIONS[rope_type]
    if rope_type == "default":
        return _compute_default_rope_parameters
    raise KeyError(rope_type)
