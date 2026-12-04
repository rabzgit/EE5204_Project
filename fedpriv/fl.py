"""One federated-learning run with the chosen knobs, plus the curious-server attacks.

Pipeline per client per round:
  local SGD on `local_steps` batches of size `batch`  ->  update (delta)
  -> [DP: clip + Gaussian noise]  -> [int8 quantization]  -> [SecAgg in groups]
The server attacks exactly what it sees: each update (group = 1) or each group sum
(group > 1). Then FedAvg. Costs are counted per client per round and turned into
EFR32xG24 energy/RAM by energy.py.
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np

from . import attacks, costs, dp, energy, quant, secagg
from .data import N_CLASSES, N_FEATURES, FedData
from .model import accuracy, grads, init_params, n_params, train_central


@dataclass
class Config:
    dataset: str = "synthetic"   # synthetic | uci_har
    data_dir: str = "data"
    seed: int = 0
    # ---- knobs
    hidden: int = 64             # model size
    dp_sigma: float = 0.0        # DP noise multiplier (0 = off)
    group: int = 1               # SecAgg group size (1 = off)
    # ---- MCU-style update
    mode: str = "full"           # full | last_layer
    quant: str = "fp32"          # fp32 | int8
    batch: int = 1
    local_steps: int = 1
    # ---- DP details
    dp_mode: str = "local"       # local: each client adds sigma*C | distributed: sigma*C/sqrt(group) inside SecAgg
    dp_clip: float = 0.0         # L2 clip; 0 = auto (median norm of server dry-run updates on held-out public data, round 0)
    dp_clip_mult: float = 1.0    # multiplies the auto clip (ignored if dp_clip is set)
    # ---- SecAgg details
    dropout: float = 0.0         # per-client dropout probability after ShareKeys
    # ---- training
    rounds: int = 100
    clients_per_round: int = 10
    lr: float = 0.05
    pretrain_epochs: int = 30
    # ---- attacks
    attack_rounds: int = 20      # attack the first N rounds' observations (0 = all)
    attack: str = "both"         # analytic | ig | both
    ig_steps: int = 300
    ig_max_obs: int = 20         # IG is slower: run it on at most this many observations per run
    # ---- radio model
    phy: str = "ieee802154"      # ieee802154 | ble_1m
    tx_dbm: int = 0


def _local_update(p, X, y, cfg: Config, rng, keys):
    w = {k: p[k].copy() for k in p}
    used = []
    for _ in range(cfg.local_steps):
        idx = rng.choice(len(y), cfg.batch, replace=False)
        used.append(idx)
        _, g = grads(w, X[idx], y[idx], keys)
        for k in g:
            w[k] -= cfg.lr * g[k]
    upd = {k: (w[k] - p[k]).astype(np.float32) for k in keys}
    idx = np.concatenate(used)
    return upd, X[idx], y[idx]


def _flat(u, keys):
    return np.concatenate([u[k].ravel() for k in keys])


def _unflat(v, ref, keys):
    out, i = {}, 0
    for k in keys:
        out[k] = v[i:i + ref[k].size].reshape(ref[k].shape).astype(np.float32)
        i += ref[k].size
    return out


def _nanmean(x):
    return float(np.mean(x)) if len(x) else float("nan")


def run(cfg: Config, data: FedData, verbose: bool = False) -> dict:
    rng = np.random.default_rng(cfg.seed)
    keys = ("W2", "b2") if cfg.mode == "last_layer" else ("W1", "b1", "W2", "b2")

    # Public data: 70% pretraining, 30% held out for calibrating the DP clip / int8 range
    # and the label-count prior (calibrating on pretraining data underestimates norms).
    perm = rng.permutation(len(data.y_aux))
    n_pre = int(0.7 * len(perm))
    X_pre, y_pre = data.X_aux[perm[:n_pre]], data.y_aux[perm[:n_pre]]
    X_cal, y_cal = data.X_aux[perm[n_pre:]], data.y_aux[perm[n_pre:]]
    p = init_params(N_FEATURES, cfg.hidden, N_CLASSES, rng)
    if cfg.pretrain_epochs > 0:
        p = train_central(p, X_pre, y_pre, cfg.pretrain_epochs, 0.05, 16, rng)
    acc0 = accuracy(p, data.X_test, data.y_test)
    x_prior = data.X_aux.mean(axis=0)
    pool = data.X_pool
    pool_norm = np.linalg.norm(pool, axis=1)
    pool_ids = {pool[i].tobytes(): i for i in range(len(pool))}
    client_ids = list(data.clients)
    p_train = n_params(p, keys)

    k = cfg.clients_per_round
    if cfg.group > 1:
        k = max(cfg.group, k - k % cfg.group)
    noise_sigma = cfg.dp_sigma / np.sqrt(cfg.group) if (cfg.dp_mode == "distributed" and cfg.group > 1) else cfg.dp_sigma

    up, down, crypto_s, train_s, clip_frac, upd_norms = [], [], [], [], [], []
    ops_sum, n_client_rounds = Counter(), 0
    participation = {c: 0 for c in client_ids}
    diverged_at, clip = 0, cfg.dp_clip
    observations = []  # (round, update-like dict, X_true, y_true, model snapshot, pbar)

    for rnd in range(cfg.rounds):
        chosen = rng.choice(client_ids, k, replace=False)
        ranges = None
        if cfg.quant == "int8":  # server sets the common int8 range from its own held-out data
            cal = [_local_update(p, X_cal, y_cal, cfg, rng, keys)[0] for _ in range(20)]
            ranges = quant.calibrate_ranges({kk: np.max([np.abs(c[kk]).max() for c in cal]) * np.ones(1)
                                             for kk in keys})
        if cfg.dp_sigma > 0 and clip <= 0:
            # Calibrated ONCE (round 0) then fixed. Re-calibrating every round creates a loop:
            # noise grows the weights -> larger update norms -> larger clip -> more noise.
            norms = [np.sqrt(sum((v.astype(np.float64) ** 2).sum() for v in
                                 _local_update(p, X_cal, y_cal, cfg, rng, keys)[0].values()))
                     for _ in range(20)]
            clip = float(np.median(norms)) * cfg.dp_clip_mult
        if cfg.quant == "int8" and cfg.dp_sigma > 0:  # cover the noise (3 sd) in the int8 range
            ranges = {kk: max(r, 3 * noise_sigma * clip) for kk, r in ranges.items()}

        sent, truth = [], []
        for c in chosen:
            participation[c] += 1
            X, y = data.clients[c]
            t0 = time.perf_counter()
            u, xs, ys = _local_update(p, X, y, cfg, rng, keys)
            if cfg.dp_sigma > 0:
                u, nrm = dp.clip_and_noise(u, clip, noise_sigma, rng)
            else:
                nrm = float(np.sqrt(sum((v.astype(np.float64) ** 2).sum() for v in u.values())))
            upd_norms.append(nrm)
            if cfg.quant == "int8":
                q, cf = quant.quantize(u, ranges)
                clip_frac.append(cf)
                u = quant.dequantize(q, ranges)
                sent.append(q)
            else:
                sent.append(u)
            train_s.append(time.perf_counter() - t0)
            truth.append((u, xs, ys))

        # ---- what the server sees
        observed = []
        agg = {kk: np.zeros_like(p[kk]) for kk in keys}
        n_agg = 0
        if cfg.group <= 1:
            for (u, xs, ys) in truth:
                observed.append((u, xs, ys))
                for kk in keys:
                    agg[kk] += u[kk]
                n_agg += 1
                up.append(costs.upload_bytes_plain(p_train, cfg.quant))
                down.append(p_train * 4)  # new global (trainable) params
                n_client_rounds += 1
        else:
            bits = 16 if cfg.quant == "int8" else 32
            for g0 in range(0, k, cfg.group):
                members = list(range(g0, g0 + cfg.group))
                if cfg.quant == "int8":
                    enc = [secagg.encode_int(_flat(sent[i], keys), bits) for i in members]
                else:
                    enc = [secagg.encode_fixed(_flat(sent[i], keys)) for i in members]
                t = cfg.group // 2 + 1
                drop = {j for j in range(cfg.group) if rng.random() < cfg.dropout}
                if cfg.group - len(drop) < t:
                    drop = set()
                tot, cc, _info = secagg.run(enc, bits, t, drop)
                if cfg.quant == "int8":
                    s = _unflat(secagg.decode_int(tot, bits).astype(np.float32), p, keys)
                    s = {kk: v * (ranges[kk] / 127) for kk, v in s.items()}
                else:
                    s = _unflat(secagg.decode_fixed(tot), p, keys)
                surv = [i for j, i in enumerate(members) if j not in drop]
                observed.append((s, np.concatenate([truth[i][1] for i in surv]),
                                 np.concatenate([truth[i][2] for i in surv])))
                for kk in keys:
                    agg[kk] += s[kk]
                n_agg += len(surv)
                for c in cc:
                    up.append(c.bytes_up)
                    down.append(c.bytes_down + p_train * 4)
                    crypto_s.append(c.seconds)
                    ops_sum.update(c.ops)
                    n_client_rounds += 1

        if cfg.attack_rounds == 0 or rnd < cfg.attack_rounds:
            snap = {kk: v.copy() for kk, v in p.items()}
            pbar = attacks.mean_softmax(p, X_cal)
            for (u, xs, ys) in observed:
                observations.append((rnd, u, xs, ys, snap, pbar))

        for kk in keys:  # FedAvg
            p[kk] += agg[kk] / max(n_agg, 1)
        if not all(np.isfinite(p[kk]).all() for kk in keys):
            diverged_at = rnd + 1
            if verbose:
                print(f"  diverged at round {diverged_at} (non-finite weights); stopping")
            break
        if verbose and (rnd + 1) % max(1, cfg.rounds // 10) == 0:
            print(f"  round {rnd + 1}/{cfg.rounds}  test acc {accuracy(p, data.X_test, data.y_test):.3f}")

    # ---- attacks on everything observed in the attacked rounds
    A = {m: [] for m in ("cos", "mse", "reid_any", "reid_frac")}
    IG = {m: [] for m in ("cos", "mse", "reid_any", "reid_frac")}
    label_acc, best_frac, h_frac = [], [], []
    # layer 1 is frozen in last-layer mode, so candidate features are computed once
    pool_h = attacks.hidden_features(p, pool) if cfg.mode == "last_layer" else None
    ig_idx = set()
    if cfg.attack in ("ig", "both") and observations:
        ig_idx = set(np.random.default_rng(cfg.seed + 1).choice(
            len(observations), min(cfg.ig_max_obs, len(observations)), replace=False).tolist())
    for i, (rnd, u, xs, ys, snap, pbar) in enumerate(observations):
        kk_ = len(ys)
        counts = attacks.estimate_label_counts(u, kk_, pbar, cfg.lr, cfg.batch)
        label_acc.append(attacks.label_hist_acc(counts, ys))
        hm = 0.0
        if pool_h is not None:
            hm = attacks.match_hidden(u, pool_h, xs, pool, pool_ids)
            h_frac.append(hm)
        a = None
        if cfg.attack in ("analytic", "both"):
            a = attacks.score(attacks.reconstruct(u, snap, x_prior), xs, pool, pool_norm, pool_ids)
            for m in A:
                A[m].append(a[m])
        if i in ig_idx:
            from . import attack_ig  # optional dependency (jax)
            labels = np.repeat(np.arange(N_CLASSES), counts)
            Xh = attack_ig.invert(u, snap, labels, x_prior, steps=cfg.ig_steps, seed=cfg.seed + i)
            s = attacks.score(Xh, xs, pool, pool_norm, pool_ids)
            for m in IG:
                IG[m].append(s[m])
            best_frac.append(max(s["reid_frac"], a["reid_frac"] if a else 0.0, hm))

    # ---- costs
    ops_avg = {op: v / max(n_client_rounds, 1) for op, v in ops_sum.items()}
    e = energy.client_round(cfg, ops_avg, float(np.mean(up)), float(np.mean(down)), cfg.phy, cfg.tx_dbm)
    eps = dp.epsilon(cfg.dp_sigma, max(participation.values())) if cfg.dp_sigma > 0 else float("inf")
    eps_client = dp.epsilon(noise_sigma, max(participation.values())) if cfg.dp_sigma > 0 else float("inf")
    res = asdict(cfg) | {
        "data_source": data.source,
        "acc_initial": acc0,
        "acc_final": float("nan") if diverged_at else accuracy(p, data.X_test, data.y_test),
        "diverged_at_round": diverged_at,
        "n_observations_attacked": len(observations),
        # analytic attack
        "attack_cos": _nanmean(A["cos"]), "attack_mse": _nanmean(A["mse"]),
        "attack_reid": _nanmean(A["reid_any"]), "attack_reid_frac": _nanmean(A["reid_frac"]),
        # optimization attack (Inverting Gradients)
        "ig_cos": _nanmean(IG["cos"]), "ig_mse": _nanmean(IG["mse"]),
        "ig_reid": _nanmean(IG["reid_any"]), "ig_reid_frac": _nanmean(IG["reid_frac"]),
        "best_reid_frac": _nanmean(best_frac),
        "label_acc": _nanmean(label_acc),
        "h_reid_frac": _nanmean(h_frac),
        # DP
        "dp_epsilon": eps,                    # vs. a server that only sees sums (distributed) / each update (local)
        "dp_epsilon_if_secagg_broken": eps_client,
        "dp_clip_used": clip if cfg.dp_sigma > 0 else 0.0,
        "dp_noise_sigma_per_client": noise_sigma,
        # costs
        "params_trainable": p_train,
        "bytes_up_per_client_round": float(np.mean(up)),
        "bytes_down_per_client_round": float(np.mean(down)),
        "ram_est_bytes": costs.ram_estimate(N_FEATURES, cfg.hidden, N_CLASSES, cfg.mode, cfg.quant, cfg.batch,
                                            cfg.group, 16 if cfg.quant == "int8" else 32)["total"],
        "train_macs_per_step": costs.train_macs_per_sample(N_FEATURES, cfg.hidden, N_CLASSES, cfg.mode) * cfg.batch,
        "pc_train_ms": 1e3 * float(np.mean(train_s)),
        "pc_crypto_ms": 1e3 * float(np.mean(crypto_s)) if crypto_s else 0.0,
        "int8_clip_frac": float(np.mean(clip_frac)) if clip_frac else 0.0,
        "median_update_norm": float(np.median(upd_norms)),
    }
    res |= {f"mcu_{kk}": v for kk, v in e.items()}
    for op, v in ops_avg.items():
        res[f"ops_{op}_per_client_round"] = v
    return res
