"""Client-side (local) differential privacy on model updates + RDP accountant.

Mechanism: clip the client's whole update to L2 norm C, add N(0, (sigma*C)^2)
per coordinate. Each release is a Gaussian mechanism with L2 sensitivity C
(replace-one-client's-update neighbouring), so it is (alpha, alpha/(2 sigma^2))-RDP
(Mironov 2017). Releases compose additively in RDP. No subsampling
amplification is claimed (conservative).
"""
from __future__ import annotations

import numpy as np

Params = dict[str, np.ndarray]


def clip_and_noise(update: Params, clip: float, sigma: float, rng: np.random.Generator) -> tuple[Params, float]:
    flat_norm = float(np.sqrt(sum(float((v.astype(np.float64) ** 2).sum()) for v in update.values())))
    scale = min(1.0, clip / (flat_norm + 1e-12))
    out = {}
    for k, v in update.items():
        out[k] = (v * scale + rng.normal(0, sigma * clip, v.shape)).astype(np.float32)
    return out, flat_norm


def epsilon(sigma: float, releases: int, delta: float = 1e-5) -> float:
    """(eps, delta)-DP of `releases` Gaussian releases with noise multiplier sigma."""
    if sigma <= 0:
        return float("inf")
    alphas = np.concatenate([np.linspace(1.01, 10, 200), np.arange(11, 512)])
    rdp = releases * alphas / (2 * sigma ** 2)
    eps = rdp + np.log(1 / delta) / (alphas - 1)
    return float(eps.min())
