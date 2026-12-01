"""Client-side cost estimates that can be computed on a PC.

These are ESTIMATES for planning. The real numbers come from the EFR32xG24 build
(linker map for RAM/flash, cycle counter / Energy Profiler for time and energy).
"""
from __future__ import annotations

F32 = 4


def train_macs_per_sample(d: int, h: int, c: int, mode: str) -> int:
    fwd = d * h + h * c
    if mode == "last_layer":
        bwd = h * c                      # dW2 only
    else:
        bwd = h * c + c * h + d * h      # dW2, dh, dW1
    return fwd + bwd


def ram_estimate(d: int, h: int, c: int, mode: str, quant: str, batch: int, group: int, secagg_bits: int) -> dict:
    """Rough peak client RAM in bytes, split by component."""
    p_all = d * h + h + h * c + c
    p_train = (h * c + c) if mode == "last_layer" else p_all
    r = {
        "model_fp32": p_all * F32,                  # needed for the forward pass
        "update_fp32": p_train * F32,               # delta / gradient accumulator
        "activations": batch * (d + 2 * h + 2 * c) * F32,
        "int8_buffer": p_train if quant == "int8" else 0,
    }
    if group > 1:
        r["secagg_masked_vec"] = p_train * secagg_bits // 8   # PRG streams into it, no full mask buffers
        r["secagg_keys_shares"] = 4 * 32 + group * (2 * 32 + 2 * 32)  # own keys + peers' pks + held shares
    r["total"] = sum(r.values())
    return r


def upload_bytes_plain(p_train: int, quant: str) -> int:
    return p_train * (1 if quant == "int8" else F32)
