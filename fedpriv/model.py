"""Two-layer MLP (561 -> H -> 6) in plain numpy, with manual backprop.

Kept deliberately small and dependency-free so the same math ports to C on the
EFR32xG24 (Cortex-M33). Hidden width H is the "model size" knob.
"""
from __future__ import annotations

import numpy as np

Params = dict[str, np.ndarray]


def init_params(d_in: int, hidden: int, n_out: int, rng: np.random.Generator) -> Params:
    return {
        "W1": (rng.normal(0, np.sqrt(2.0 / d_in), (hidden, d_in))).astype(np.float32),
        "b1": np.zeros(hidden, np.float32),
        "W2": (rng.normal(0, np.sqrt(1.0 / hidden), (n_out, hidden))).astype(np.float32),
        "b2": np.zeros(n_out, np.float32),
    }


def forward(p: Params, X: np.ndarray):
    z1 = X @ p["W1"].T + p["b1"]
    h = np.maximum(z1, 0)
    z2 = h @ p["W2"].T + p["b2"]
    z2 = z2 - z2.max(axis=1, keepdims=True)
    e = np.exp(z2)
    P = e / e.sum(axis=1, keepdims=True)
    return z1, h, P


def predict(p: Params, X: np.ndarray) -> np.ndarray:
    return forward(p, X)[2].argmax(axis=1)


def accuracy(p: Params, X: np.ndarray, y: np.ndarray) -> float:
    return float((predict(p, X) == y).mean())


def grads(p: Params, X: np.ndarray, y: np.ndarray, trainable=("W1", "b1", "W2", "b2")) -> tuple[float, Params]:
    """Mean cross-entropy loss and gradients for the trainable tensors."""
    B = X.shape[0]
    z1, h, P = forward(p, X)
    loss = float(-np.log(P[np.arange(B), y] + 1e-12).mean())
    dz2 = P.copy()
    dz2[np.arange(B), y] -= 1.0
    dz2 /= B
    g: Params = {}
    if "W2" in trainable:
        g["W2"] = dz2.T @ h
    if "b2" in trainable:
        g["b2"] = dz2.sum(axis=0)
    if "W1" in trainable or "b1" in trainable:
        dz1 = (dz2 @ p["W2"]) * (z1 > 0)
        if "W1" in trainable:
            g["W1"] = dz1.T @ X
        if "b1" in trainable:
            g["b1"] = dz1.sum(axis=0)
    return loss, {k: v.astype(np.float32) for k, v in g.items()}


def n_params(p: Params, keys=None) -> int:
    keys = keys or p.keys()
    return int(sum(p[k].size for k in keys))


def train_central(p: Params, X, y, epochs: int, lr: float, batch: int, rng, trainable=("W1", "b1", "W2", "b2")) -> Params:
    """Plain SGD; used by the server to pretrain on its public data."""
    p = {k: v.copy() for k, v in p.items()}
    for _ in range(epochs):
        idx = rng.permutation(len(y))
        for i in range(0, len(y), batch):
            b = idx[i:i + batch]
            _, g = grads(p, X[b], y[b], trainable)
            for k in g:
                p[k] -= lr * g[k]
    return p
