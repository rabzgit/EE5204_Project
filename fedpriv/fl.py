"""One federated-learning run with the chosen knobs, plus the curious-server attack.

Pipeline per client per round:
  local SGD on `local_steps` batches of size `batch`  ->  update (delta)
  -> [DP: clip + Gaussian noise]  -> [int8 quantization]  -> [SecAgg in groups]
The server attacks whatever it actually sees: each update (group=1) or each
group sum (group>1). Then FedAvg.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np

from . import attacks, costs, dp, quant, secagg
from .data import N_CLASSES, N_FEATURES, FedData
from .model import accuracy, grads, init_params, n_params, train_central


@dataclass
class Config:
    dataset: str = "synthetic"   # synthetic | uci_har
    data_dir: str = "data"
    seed: int = 0
    hidden: int = 64             # KNOB: model size
    mode: str = "full"           # full | last_layer   (MCU-style: last_layer)
    quant: str = "fp32"          # fp32 | int8         (MCU-style: int8)
    dp_sigma: float = 0.0        # KNOB: DP noise multiplier (0 = off)
    dp_clip: float = 0.0         # L2 clip on the whole update; 0 = auto (median norm of server's dry-run updates on public data, per round)
    group: int = 1               # KNOB: SecAgg group size (1 = off)
    dropout: float = 0.0         # per-client SecAgg dropout probability
    rounds: int = 100
    clients_per_round: int = 10
    local_steps: int = 1
    batch: int = 1               # MCU-style: 1
    lr: float = 0.05
    pretrain_epochs: int = 30    # server pretraining on public data (layer 1 frozen in last_layer mode)
    attack_rounds: int = 20      # attack the first N rounds' observations (0 = all)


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


def run(cfg: Config, data: FedData, verbose: bool = False) -> dict:
    rng = np.random.default_rng(cfg.seed)
    keys = ("W2", "b2") if cfg.mode == "last_layer" else ("W1", "b1", "W2", "b2")

    # Server pretrains on its public data. In last_layer mode layer 1 is then frozen.
    # Public data is split: 70% for pretraining, 30% held out for calibrating the
    # DP clip and int8 range (calibrating on pretraining data underestimates norms).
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
    client_ids = list(data.clients)
    p_train = n_params(p, keys)

    k = cfg.clients_per_round
    if cfg.group > 1:
        k = max(cfg.group, k - k % cfg.group)

    att = {"cos": [], "reid": [], "mse": []}
    label_hits = []
    up, down, crypto_s, train_s, clip_frac, upd_norms = [], [], [], [], [], []
    ops_total, n_client_rounds, clips_used = {}, 0, []
    diverged_at = 0
    clip = cfg.dp_clip
    participation = {c: 0 for c in client_ids}

    for rnd in range(cfg.rounds):
        chosen = rng.choice(client_ids, k, replace=False)
        ranges = None
        if cfg.quant == "int8":  # server calibrates the common int8 range on its own data
            cal = [_local_update(p, X_cal, y_cal, cfg, rng, keys)[0] for _ in range(20)]
            ranges = quant.calibrate_ranges({kk: np.max([np.abs(c[kk]).max() for c in cal]) * np.ones(1)
                                             for kk in keys})
        if cfg.dp_sigma > 0 and clip <= 0:
            # Server calibrates the clip ONCE (round 0) on held-out public data, then keeps it
            # fixed. Re-calibrating every round creates a loop: noise grows the weights,
            # which grows update norms, which grows the clip and the noise.
            norms = [np.sqrt(sum((v.astype(np.float64) ** 2).sum() for v in
                                 _local_update(p, X_cal, y_cal, cfg, rng, keys)[0].values()))
                     for _ in range(20)]
            clip = float(np.median(norms))
        if cfg.dp_sigma > 0:
            clips_used.append(clip)
        if cfg.quant == "int8" and cfg.dp_sigma > 0:
            # noise dominates the update; widen the int8 range to cover it (3 sigma)
            ranges = {kk: max(r, 3 * cfg.dp_sigma * clip) for kk, r in ranges.items()}

        sent, truth = [], []
        for c in chosen:
            participation[c] += 1
            X, y = data.clients[c]
            t0 = time.perf_counter()
            u, xs, ys = _local_update(p, X, y, cfg, rng, keys)
            if cfg.dp_sigma > 0:
                u, nrm = dp.clip_and_noise(u, clip, cfg.dp_sigma, rng)
                upd_norms.append(nrm)
            else:
                upd_norms.append(float(np.sqrt(sum((v ** 2).sum() for v in u.values()))))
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
        observed = []  # (update-like dict, true samples, true labels or None)
        agg = {kk: np.zeros_like(p[kk]) for kk in keys}
        n_agg = 0
        if cfg.group <= 1:
            for (u, xs, ys) in truth:
                observed.append((u, xs, ys))
                for kk in keys:
                    agg[kk] += u[kk]
                n_agg += 1
                b = costs.upload_bytes_plain(p_train, cfg.quant) + (4 * len(keys) if cfg.quant == "int8" else 0)
                up.append(b)
                down.append(p_train * 4)  # receives the model update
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
                xs = np.concatenate([truth[i][1] for i in surv])
                observed.append((s, xs, None))
                for kk in keys:
                    agg[kk] += s[kk]
                n_agg += len(surv)
                for c in cc:
                    up.append(c.bytes_up)
                    down.append(c.bytes_down + p_train * 4)
                    crypto_s.append(c.seconds)
                    for op, v in c.ops.items():
                        ops_total[op] = ops_total.get(op, 0) + v
                    n_client_rounds += 1

        if cfg.attack_rounds == 0 or rnd < cfg.attack_rounds:
            for (u, xs, ys) in observed:
                x_hat = attacks.reconstruct(u, p, x_prior)
                sc = attacks.score(x_hat, xs, pool, pool_norm)
                for kk in att:
                    att[kk].append(sc[kk])
                if ys is not None and len(ys) == 1:
                    label_hits.append(float(attacks.leak_label(u) == ys[0]))

        for kk in keys:  # FedAvg
            p[kk] += agg[kk] / max(n_agg, 1)
        if not all(np.isfinite(p[kk]).all() for kk in keys):
            diverged_at = rnd + 1
            if verbose:
                print(f"  diverged at round {diverged_at} (non-finite weights); stopping")
            break
        if verbose and (rnd + 1) % max(1, cfg.rounds // 10) == 0:
            print(f"  round {rnd + 1}/{cfg.rounds}  test acc {accuracy(p, data.X_test, data.y_test):.3f}")

    ram = costs.ram_estimate(N_FEATURES, cfg.hidden, N_CLASSES, cfg.mode, cfg.quant, cfg.batch,
                             cfg.group, 16 if cfg.quant == "int8" else 32)
    eps = dp.epsilon(cfg.dp_sigma, max(participation.values())) if cfg.dp_sigma > 0 else float("inf")
    res = asdict(cfg) | {
        "data_source": data.source,
        "acc_initial": acc0,
        "acc_final": float("nan") if diverged_at else accuracy(p, data.X_test, data.y_test),
        "diverged_at_round": diverged_at,
        "attack_cos": float(np.mean(att["cos"])) if att["cos"] else float("nan"),
        "attack_reid": float(np.mean(att["reid"])) if att["reid"] else float("nan"),
        "attack_mse": float(np.mean(att["mse"])) if att["mse"] else float("nan"),
        "label_leak_acc": float(np.mean(label_hits)) if label_hits else float("nan"),
        "dp_epsilon": eps,
        "params_trainable": p_train,
        "bytes_up_per_client_round": float(np.mean(up)),
        "bytes_down_per_client_round": float(np.mean(down)),
        "ram_est_bytes": ram["total"],
        "train_macs_per_step": costs.train_macs_per_sample(N_FEATURES, cfg.hidden, N_CLASSES, cfg.mode) * cfg.batch,
        "pc_train_ms": 1e3 * float(np.mean(train_s)),
        "pc_crypto_ms": 1e3 * float(np.mean(crypto_s)) if crypto_s else 0.0,
        "int8_clip_frac": float(np.mean(clip_frac)) if clip_frac else 0.0,
        "median_update_norm": float(np.median(upd_norms)),
        "dp_clip_used": float(np.mean(clips_used)) if clips_used else cfg.dp_clip,
        "energy_mJ": float("nan"),  # only measurable on the board
    }
    for op, v in ops_total.items():
        res[f"ops_{op}_per_client_round"] = v / max(n_client_rounds, 1)
    return res
