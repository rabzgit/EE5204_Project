"""Honest-but-curious server attacks on what it receives (a client update or a group sum).

1. Label leakage (iDLG, Zhao et al. 2020): with softmax cross-entropy and batch 1,
   the output-bias gradient is p - onehot(y), so its only negative entry is the label.
2. Analytic input reconstruction from a fully connected layer
   (Phong et al. 2017; Geiping et al. 2020 Sec. 3): for batch 1,
   dW = delta * a^T and db = delta, so every row i gives a = dW_i / db_i.
   We use the least-squares estimate a_hat = sum_i db_i dW_i / sum_i db_i^2,
   which is exact without noise and the best linear estimate under Gaussian noise.
   - full model trained: a = x (raw features) from layer 1.
   - last layer only:    a = h (hidden features) from layer 2; then the server, which
     knows the frozen layer 1, inverts h -> x on the active ReLU units with a
     minimum-change solution around a prior (mean of its public data).

Update convention: update = new_params - old_params (= -lr * sum of gradients),
so we negate it to get a pseudo-gradient; the scale cancels in the estimates.
"""
from __future__ import annotations

import numpy as np

Params = dict[str, np.ndarray]


def leak_label(update: Params) -> int:
    return int(np.argmin(-update["b2"]))


def _ls_rows(dW: np.ndarray, db: np.ndarray) -> np.ndarray:
    den = float((db.astype(np.float64) ** 2).sum())
    if den == 0:
        return np.zeros(dW.shape[1], np.float32)
    return ((db.astype(np.float64) @ dW.astype(np.float64)) / den).astype(np.float32)


def reconstruct(update: Params, model: Params, x_prior: np.ndarray, act_tol: float = 1e-6) -> np.ndarray:
    g = {k: -v for k, v in update.items()}
    if "W1" in g:
        return _ls_rows(g["W1"], g["b1"])
    # last-layer-only: recover hidden h, then invert the frozen first layer
    h = _ls_rows(g["W2"], g["b2"])
    active = h > act_tol
    if not active.any():
        return x_prior.astype(np.float32)
    A = model["W1"][active].astype(np.float64)
    r = h[active] - model["b1"][active] - A @ x_prior
    dx = np.linalg.lstsq(A, r, rcond=None)[0]
    return (x_prior + dx).astype(np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def score(x_hat: np.ndarray, x_true: np.ndarray, pool: np.ndarray, pool_norm: np.ndarray | None = None) -> dict:
    """x_true: (k, d) samples behind the observed update (k = group size * batch).

    cos   : best cosine similarity to any of the true samples
    reid  : 1 if x_hat's nearest neighbour (cosine) in the whole client pool is one
            of the true samples, i.e. the server can point to the exact record
    mse   : MSE to the best-matching true sample
    """
    cs = [cosine(x_hat, x) for x in x_true]
    j = int(np.argmax(cs))
    pn = pool_norm if pool_norm is not None else np.linalg.norm(pool, axis=1)
    sims = (pool @ x_hat) / (pn * np.linalg.norm(x_hat) + 1e-12)
    nn = pool[int(np.argmax(sims))]
    reid = any(np.array_equal(nn, x) for x in x_true)
    return {"cos": cs[j], "mse": float(((x_hat - x_true[j]) ** 2).mean()), "reid": float(reid)}
