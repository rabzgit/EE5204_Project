"""Honest-but-curious server attacks on what it receives (a client update or a group sum).

1. Labels
   - k = 1 sample behind the update: iDLG (Zhao et al. 2020). With softmax
     cross-entropy the output-bias gradient is p - onehot(y), so its only
     negative entry is the label.
   - k > 1 (several local steps, or a SecAgg group sum): label-count estimation
     in the style of LLG (Wainakh et al., PETS 2022): the summed output-bias
     gradient is sum_s (p_s - y_s), so  count_c ~= k * pbar_c - G_c, where pbar is
     the model's mean softmax on the server's public data.
2. Analytic input reconstruction from a fully connected layer
   (Phong et al. 2017; Geiping et al. 2020 Sec. 3): for batch 1, dW = delta a^T and
   db = delta, so a = dW_i / db_i for every row i. We use the least-squares estimate
   a_hat = sum_i db_i dW_i / sum_i db_i^2 (exact without noise).
   - full model trained: a = x (raw features) from layer 1.
   - last layer only:    a = h (hidden features) from layer 2; the server, which knows
     the frozen layer 1, then inverts h -> x on the active ReLU units with a
     minimum-change solution around a prior (mean of its public data).
3. Optimization-based reconstruction (Inverting Gradients): see attack_ig.py.

Update convention: update = new_params - old_params (= -lr * sum of gradients).
"""
from __future__ import annotations

import numpy as np

from .model import forward

Params = dict[str, np.ndarray]


# ---------------------------------------------------------------- labels
def leak_label(update: Params) -> int:
    return int(np.argmin(-update["b2"]))


def estimate_label_counts(update: Params, k: int, pbar: np.ndarray, lr: float, batch: int) -> np.ndarray:
    """Estimated label histogram (length C, sums to k) behind an update or group sum."""
    if k == 1:
        c = np.zeros_like(pbar, dtype=np.int64)
        c[leak_label(update)] = 1
        return c
    G = -update["b2"].astype(np.float64) / lr * batch  # = sum_s (p_s - y_s)
    raw = np.clip(k * pbar - G, 0, None)
    if raw.sum() == 0:
        raw = np.ones_like(raw)
    raw = raw / raw.sum() * k
    c = np.floor(raw).astype(np.int64)
    for i in np.argsort(-(raw - c))[: k - c.sum()]:  # largest remainder
        c[i] += 1
    return c


def label_hist_acc(est: np.ndarray, true_labels: np.ndarray) -> float:
    """Fraction of the k labels recovered (histogram overlap). = label accuracy when k = 1."""
    t = np.bincount(true_labels, minlength=len(est))
    return float(np.minimum(est, t).sum() / max(len(true_labels), 1))


def mean_softmax(p: Params, X: np.ndarray) -> np.ndarray:
    return forward(p, X)[2].mean(axis=0)


# ---------------------------------------------------------------- analytic reconstruction
def _ls_rows(dW: np.ndarray, db: np.ndarray) -> np.ndarray:
    den = float((db.astype(np.float64) ** 2).sum())
    if den == 0:
        return np.zeros(dW.shape[1], np.float32)
    return ((db.astype(np.float64) @ dW.astype(np.float64)) / den).astype(np.float32)


def reconstruct(update: Params, model: Params, x_prior: np.ndarray, act_tol: float = 1e-6) -> np.ndarray:
    g = {k: -v for k, v in update.items()}
    if "W1" in g:
        return _ls_rows(g["W1"], g["b1"])
    h = _ls_rows(g["W2"], g["b2"])
    active = h > act_tol
    if not active.any():
        return x_prior.astype(np.float32)
    A = model["W1"][active].astype(np.float64)
    r = h[active] - model["b1"][active] - A @ x_prior
    dx = np.linalg.lstsq(A, r, rcond=None)[0]
    return (x_prior + dx).astype(np.float32)


# ---------------------------------------------------------------- hidden-space matching (last layer only)
def hidden_features(model: Params, X: np.ndarray) -> np.ndarray:
    """Unit-norm outputs of the frozen layer 1, which the server knows."""
    h = np.maximum(X @ model["W1"].T + model["b1"], 0.0).astype(np.float64)
    return h / (np.linalg.norm(h, axis=1, keepdims=True) + 1e-12)


def match_hidden(update: Params, pool_h: np.ndarray, x_true: np.ndarray, pool: np.ndarray, pool_ids: dict) -> float:
    """Recover h from the last-layer update and pick the nearest candidate in h space.
    One guess per observation, so for a group sum of k records this is at most 1/k.
    Returns the fraction of the true records identified."""
    h = _ls_rows(-update["W2"], -update["b2"]).astype(np.float64)
    if not np.any(h):
        return 0.0
    guess = int(np.argmax(pool_h @ h))
    true_idx = {pool_ids.get(x.astype(pool.dtype).tobytes(), -1) for x in x_true}
    return float(guess in true_idx) / len(x_true)


# ---------------------------------------------------------------- scoring
def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def score(x_hat: np.ndarray, x_true: np.ndarray, pool: np.ndarray, pool_norm: np.ndarray | None = None,
          pool_ids: dict | None = None) -> dict:
    """x_hat: (m, d) reconstructions (m = 1 for the analytic attack); x_true: (k, d) records
    behind the observation; pool: all client training records (re-identification candidates).

    reid_any : 1 if at least one reconstruction's nearest neighbour (cosine) in the pool
               is one of the true records (server can point at a real record)
    reid_frac: fraction of the k true records that are some reconstruction's nearest neighbour
    cos      : mean over true records of the best cosine similarity to any reconstruction
    mse      : mean over true records of the MSE to the best-matching reconstruction
    """
    x_hat = np.atleast_2d(x_hat).astype(np.float64)
    pn = pool_norm if pool_norm is not None else np.linalg.norm(pool, axis=1)
    hn = np.linalg.norm(x_hat, axis=1) + 1e-12
    nn_idx = np.argmax((x_hat @ pool.T) / (hn[:, None] * pn[None, :] + 1e-12), axis=1)
    if pool_ids is None:
        pool_ids = {pool[i].tobytes(): i for i in range(len(pool))}
    true_idx = {pool_ids.get(x.astype(pool.dtype).tobytes(), -1) for x in x_true}
    hits = true_idx & set(nn_idx.tolist())
    C = (x_true @ x_hat.T) / (np.linalg.norm(x_true, axis=1)[:, None] * hn[None, :] + 1e-12)
    best = C.argmax(axis=1)
    mse = ((x_true - x_hat[best]) ** 2).mean(axis=1)
    return {"cos": float(C.max(axis=1).mean()), "mse": float(mse.mean()),
            "reid_any": float(len(hits) > 0), "reid_frac": len(hits) / len(x_true)}
