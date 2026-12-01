"""int8 update quantization with a server-broadcast common scale.

A common (not per-client) scale is needed so that int8 updates can be summed
inside secure aggregation. The server picks the range each round from an
update it computes on its own public data, so no client data is used.
"""
from __future__ import annotations

import numpy as np

Params = dict[str, np.ndarray]


def calibrate_ranges(aux_update: Params, margin: float = 2.0, floor: float = 1e-6) -> dict[str, float]:
    return {k: max(float(np.abs(v).max()) * margin, floor) for k, v in aux_update.items()}


def quantize(update: Params, ranges: dict[str, float]) -> tuple[dict[str, np.ndarray], float]:
    """Returns int8 tensors and the fraction of coordinates that had to be clipped."""
    q, clipped, total = {}, 0, 0
    for k, v in update.items():
        r = ranges[k]
        clipped += int((np.abs(v) > r).sum())
        total += v.size
        q[k] = np.clip(np.round(v / r * 127), -127, 127).astype(np.int8)
    return q, clipped / max(total, 1)


def dequantize(q: dict[str, np.ndarray], ranges: dict[str, float]) -> Params:
    return {k: v.astype(np.float32) * (ranges[k] / 127) for k, v in q.items()}
