import itertools
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fedpriv import attacks, dp, quant, secagg, shamir  # noqa: E402
from fedpriv.data import make_synthetic  # noqa: E402
from fedpriv.fl import Config, run  # noqa: E402
from fedpriv.model import grads, init_params  # noqa: E402


def test_shamir_threshold():
    s = os.urandom(32)
    sh = shamir.split(s, 6, 3)
    for c in itertools.combinations(range(1, 7), 3):
        assert shamir.combine({k: sh[k] for k in c}) == s
    assert shamir.combine({1: sh[1], 2: sh[2]}) != s


@pytest.mark.parametrize("bits", [16, 32])
@pytest.mark.parametrize("drop", [set(), {0}, {1, 4}])
def test_secagg_sum(bits, drop):
    rng = np.random.default_rng(1)
    xs = [rng.integers(-100, 100, 500) for _ in range(6)]
    tot, costs, info = secagg.run([secagg.encode_int(x, bits) for x in xs], bits, dropouts=drop)
    want = sum(x for i, x in enumerate(xs) if i not in drop)
    assert (secagg.decode_int(tot, bits) == want).all()
    assert all(c.ops["x25519_keygen"] == 2 for c in costs)


def test_prg_output_roughly_uniform():
    out = secagg._prg(os.urandom(32), 4096, 16, None)
    assert abs(out.mean() / 65535 - 0.5) < 0.05


def test_fixed_point_roundtrip():
    x = np.random.default_rng(0).normal(0, 0.1, 1000).astype(np.float32)
    assert np.abs(secagg.decode_fixed(secagg.encode_fixed(x)) - x).max() < 2 ** -16


def _batch1_update(mode):
    rng = np.random.default_rng(0)
    p = init_params(561, 32, 6, rng)
    x = rng.uniform(-1, 1, (1, 561)).astype(np.float32)
    y = np.array([3])
    keys = ("W2", "b2") if mode == "last_layer" else ("W1", "b1", "W2", "b2")
    _, g = grads(p, x, y, keys)
    return p, x, y, {k: -0.05 * v for k, v in g.items()}


def test_label_leak_exact():
    _, _, y, u = _batch1_update("full")
    assert attacks.leak_label(u) == y[0]


def test_analytic_reconstruction_exact_full_model():
    p, x, _, u = _batch1_update("full")
    x_hat = attacks.reconstruct(u, p, np.zeros(561, np.float32))
    assert attacks.cosine(x_hat, x[0]) > 0.9999


def test_last_layer_recovers_hidden_projection():
    p, x, _, u = _batch1_update("last_layer")
    x_hat = attacks.reconstruct(u, p, np.zeros(561, np.float32))
    # with hidden width 32 << 561 only a projection is recoverable: positive but < 1
    c = attacks.cosine(x_hat, x[0])
    assert 0.0 < c < 0.99


def test_int8_roundtrip_error():
    u = {"a": np.random.default_rng(0).normal(0, 1, 1000).astype(np.float32)}
    r = quant.calibrate_ranges(u, margin=1.0)
    q, cf = quant.quantize(u, r)
    assert cf == 0
    assert np.abs(quant.dequantize(q, r)["a"] - u["a"]).max() <= r["a"] / 127 / 2 + 1e-6


def test_dp_epsilon_monotone():
    assert dp.epsilon(1.0, 10) > dp.epsilon(2.0, 10)
    assert dp.epsilon(1.0, 20) > dp.epsilon(1.0, 10)
    assert dp.epsilon(0.0, 1) == float("inf")


def test_dp_clip_bounds_norm():
    rng = np.random.default_rng(0)
    u = {"a": rng.normal(0, 5, 100).astype(np.float32)}
    out, _ = dp.clip_and_noise(u, 1.0, 0.0, rng)
    assert np.linalg.norm(out["a"]) <= 1.0 + 1e-5


def test_fl_end_to_end_smoke():
    d = make_synthetic(n_subjects=8, per_subject=60, n_test=200)
    r = run(Config(rounds=5, clients_per_round=5, group=5, quant="int8", dp_sigma=0.1, hidden=16), d)
    assert r["diverged_at_round"] == 0
    assert r["bytes_up_per_client_round"] > 0
    assert 0 <= r["attack_reid"] <= 1
