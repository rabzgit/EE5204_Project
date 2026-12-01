"""Sweep the three knobs (DP noise, SecAgg group size, model size) x update style.

Examples
  python experiments/run_sweep.py --dataset synthetic --quick          # ~1 min smoke test
  python experiments/run_sweep.py --dataset uci_har --seeds 3          # real run
  python experiments/run_sweep.py --dataset uci_har --sigma 0 0.05 --group 1 5 --hidden 64
"""
from __future__ import annotations

import argparse
import csv
import itertools
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fedpriv.data import load  # noqa: E402
from fedpriv.fl import Config, run  # noqa: E402

_DATA = {}


def _job(cfg: Config):
    key = (cfg.dataset, cfg.data_dir)
    if key not in _DATA:
        _DATA[key] = load(cfg.dataset, cfg.data_dir)
    return run(cfg, _DATA[key])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="synthetic", choices=["synthetic", "uci_har"])
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--hidden", type=int, nargs="+", default=[16, 64, 128])
    ap.add_argument("--mode", nargs="+", default=["full", "last_layer"])
    ap.add_argument("--quant", nargs="+", default=["fp32", "int8"])
    ap.add_argument("--sigma", type=float, nargs="+", default=[0.0, 0.01, 0.03, 0.1, 0.3])
    ap.add_argument("--group", type=int, nargs="+", default=[1, 5, 10])
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--rounds", type=int, default=150)
    ap.add_argument("--local-steps", type=int, default=1)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--quick", action="store_true", help="tiny grid for a smoke test")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    if a.quick:
        a.hidden, a.sigma, a.group, a.rounds = [32], [0.0, 0.1], [1, 5], 30

    load(a.dataset, a.data_dir)  # download once, before forking workers

    cfgs = [Config(dataset=a.dataset, data_dir=a.data_dir, seed=s, hidden=h, mode=m, quant=q,
                   dp_sigma=sg, group=g, dropout=a.dropout, rounds=a.rounds,
                   local_steps=a.local_steps, batch=a.batch)
            for s, h, m, q, sg, g in itertools.product(range(a.seeds), a.hidden, a.mode, a.quant, a.sigma, a.group)]
    out = a.out or os.path.join("results", f"sweep_{a.dataset}_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    print(f"{len(cfgs)} runs -> {out}")

    rows, failed = [], 0
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(_job, c): c for c in cfgs}
        for i, f in enumerate(as_completed(futs), 1):
            c = futs[f]
            try:
                r = f.result()
                rows.append(r)
                print(f"[{i}/{len(cfgs)}] h={c.hidden} {c.mode} {c.quant} sigma={c.dp_sigma} group={c.group} "
                      f"seed={c.seed}: acc={r['acc_final']:.3f} reid={r['attack_reid']:.2f} "
                      f"up={r['bytes_up_per_client_round']:.0f}B")
            except Exception:
                failed += 1
                print(f"[{i}/{len(cfgs)}] FAILED {c}")
                traceback.print_exc()
    cols = sorted({k for r in rows for k in r})
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"done in {time.time() - t0:.0f}s, {len(rows)} ok, {failed} failed -> {out}")


if __name__ == "__main__":
    main()
