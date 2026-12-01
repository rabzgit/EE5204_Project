"""Optimization-based gradient inversion: Inverting Gradients (Geiping et al., NeurIPS 2020),
the cosine-similarity successor of DLG (Zhu et al., NeurIPS 2019).

The server optimizes k dummy inputs X' so that the gradient they would produce
matches the observed update in cosine similarity:

    min_X'  1 - cos( grad_theta L(X', Y_hat), g_obs )  +  lam * mean((X' - x_prior)^2)

k = number of samples behind the observation (local_steps * batch for a single
client, times the group size for a SecAgg sum). X' = tanh(Z) keeps features in
[-1, 1] (UCI HAR features are normalised to that range). Labels Y_hat are
estimated first (iDLG for k = 1, label-count estimation for k > 1) and held fixed.

Needs `jax` (server-side only; nothing here runs on the MCU).
"""
from __future__ import annotations

from functools import partial

import numpy as np

try:
    import jax
    import jax.numpy as jnp
except ImportError as e:  # pragma: no cover
    raise ImportError("attack_ig needs jax: pip install jax") from e

KEYS_ALL = ("W1", "b1", "W2", "b2")


def _flat(tree, keys):
    return jnp.concatenate([tree[k].ravel() for k in keys])


@partial(jax.jit, static_argnames=("keys", "steps"))
def _invert(params, g_obs, Y, z0, x_prior, keys, steps, lr, lam):
    frozen = {k: params[k] for k in KEYS_ALL if k not in keys}
    train = {k: params[k] for k in keys}
    g_obs = g_obs / (jnp.linalg.norm(g_obs) + 1e-12)

    def model_grad(X):
        def loss(tr):
            p = {**frozen, **tr}
            h = jnp.maximum(X @ p["W1"].T + p["b1"], 0.0)
            z = h @ p["W2"].T + p["b2"]
            return -(Y * jax.nn.log_softmax(z)).sum()
        return _flat(jax.grad(loss)(train), keys)

    def objective(Z):
        X = jnp.tanh(Z)
        g = model_grad(X)
        cos = g @ g_obs / (jnp.linalg.norm(g) + 1e-12)
        return 1.0 - cos + lam * jnp.mean((X - x_prior) ** 2)

    vg = jax.value_and_grad(objective)
    b1, b2, eps = 0.9, 0.999, 1e-8

    def step(i, s):
        Z, m, v, best_Z, best_f = s
        f, g = vg(Z)
        better = f < best_f
        best_Z = jnp.where(better, Z, best_Z)
        best_f = jnp.where(better, f, best_f)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        t = i + 1
        Z = Z - lr * (m / (1 - b1 ** t)) / (jnp.sqrt(v / (1 - b2 ** t)) + eps)
        return Z, m, v, best_Z, best_f

    s0 = (z0, jnp.zeros_like(z0), jnp.zeros_like(z0), z0, jnp.inf)
    _, _, _, best_Z, best_f = jax.lax.fori_loop(0, steps, step, s0)
    return jnp.tanh(best_Z), best_f


def invert(update: dict, params: dict, labels: np.ndarray, x_prior: np.ndarray,
           steps: int = 300, lr: float = 0.05, lam: float = 1e-3, seed: int = 0) -> np.ndarray:
    """Returns (k, d) reconstructed inputs, one per estimated label."""
    keys = tuple(k for k in KEYS_ALL if k in update)
    g_obs = -_flat({k: jnp.asarray(update[k]) for k in keys}, keys)  # update = -lr * grad
    k = len(labels)
    n_out = params["b2"].shape[0]
    Y = jax.nn.one_hot(jnp.asarray(labels), n_out)
    rng = np.random.default_rng(seed)
    x0 = np.clip(x_prior[None, :] + 0.1 * rng.normal(size=(k, x_prior.size)), -0.99, 0.99)
    z0 = jnp.arctanh(jnp.asarray(x0, jnp.float32))
    p = {kk: jnp.asarray(v) for kk, v in params.items()}
    X, _ = _invert(p, g_obs, Y, z0, jnp.asarray(x_prior, jnp.float32), keys, steps, lr, lam)
    return np.asarray(X)
