"""Sweep the knobs and write one CSV row per run.

Presets (each is a separate experiment; combine with --dataset uci_har --seeds 3):
  main        3 knobs x MCU-style updates: hidden x mode x quant x sigma x group     (240 runs/seed)
  dpmode      local vs distributed DP inside SecAgg groups                           ( 32 runs/seed)
  dropout     SecAgg client dropout: privacy (fewer in the sum) and cost             ( 16 runs/seed)
  localsteps  more local steps per round: attack gets harder, accuracy changes       ( 16 runs/seed)
  clipcheck   DP clip multiplier 1/3/10: pick one before rerunning DP configs        ( 18 runs/seed)
  smoke       tiny grid, ~10 s

  # rerun only the configs affected by the fixes (last_layer or DP), keep the other rows:
  python experiments/run_sweep.py --rerun results/main_uci_har_X.csv --clip-mult 3

  python experiments/run_sweep.py --preset smoke
  python experiments/run_sweep.py --preset main --dataset uci_har --seeds 3
  python experiments/run_sweep.py --dataset uci_har --hidden 32 --sigma 0 0.05 --group 1 5   # custom grid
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
from dataclasses import fields, replace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fedpriv.data import load  # noqa: E402
from fedpriv.fl import Config, run  # noqa: E402

PRESETS = {
    "main": dict(hidden=[16, 32, 64, 128], mode=["full", "last_layer"], quant=["fp32", "int8"],
                 sigma=[0.0, 0.01, 0.03, 0.1, 0.3], group=[1, 5, 10]),
    "dpmode": dict(hidden=[32], mode=["full", "last_layer"], quant=["int8"], sigma=[0.01, 0.03, 0.1, 0.3],
                   group=[5, 10], dp_mode=["local", "distributed"]),
    "dropout": dict(hidden=[32], mode=["full", "last_layer"], quant=["int8"], sigma=[0.0], group=[5, 10],
                    dropout=[0.0, 0.1, 0.2, 0.3]),
    "localsteps": dict(hidden=[32], mode=["full", "last_layer"], quant=["int8"], sigma=[0.0], group=[1, 5],
                       local_steps=[1, 2, 5, 10]),
    "clipcheck": dict(hidden=[32], mode=["full", "last_layer"], quant=["int8"], sigma=[0.01, 0.03, 0.1],
                      group=[5], clip_mult=[1.0, 3.0, 10.0]),
    "smoke": dict(hidden=[32], mode=["full", "last_layer"], quant=["int8"], sigma=[0.0, 0.1], group=[1, 5],
                  rounds=30),
}

_DATA = {}


def _job(cfg: Config):
    key = (cfg.dataset, cfg.data_dir)
    if key not in _DATA:
        _DATA[key] = load(cfg.dataset, cfg.data_dir)
    return run(cfg, _DATA[key])


def _from_row(row: dict) -> Config:
    """Rebuild the Config of an earlier run from its CSV row."""
    kw = {}
    for fld in fields(Config):
        if row.get(fld.name, "") != "":
            t = type(fld.default)
            kw[fld.name] = int(float(row[fld.name])) if t is int else t(row[fld.name])
    return Config(**kw)


def _affected(c: Config) -> bool:
    return c.mode == "last_layer" or c.dp_sigma > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS), default=None)
    ap.add_argument("--dataset", default="synthetic", choices=["synthetic", "uci_har"])
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--hidden", type=int, nargs="+")
    ap.add_argument("--mode", nargs="+")
    ap.add_argument("--quant", nargs="+")
    ap.add_argument("--sigma", type=float, nargs="+")
    ap.add_argument("--group", type=int, nargs="+")
    ap.add_argument("--dp-mode", nargs="+", dest="dp_mode")
    ap.add_argument("--dropout", type=float, nargs="+")
    ap.add_argument("--local-steps", type=int, nargs="+", dest="local_steps")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--rounds", type=int)
    ap.add_argument("--attack", default="both", choices=["analytic", "ig", "both"])
    ap.add_argument("--ig-max-obs", type=int, default=20)
    ap.add_argument("--phy", default="ieee802154", choices=["ieee802154", "ble_1m"])
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", default=None)
    ap.add_argument("--rerun", default=None, help="old CSV: rerun only affected rows, copy the rest")
    ap.add_argument("--clip-mult", type=float, default=None, dest="clip_mult")
    a = ap.parse_args()

    grid = dict(hidden=[32], mode=["full", "last_layer"], quant=["fp32", "int8"], sigma=[0.0, 0.1],
                group=[1, 5], dp_mode=["local"], dropout=[0.0], local_steps=[1], rounds=150)
    if a.preset:
        grid |= PRESETS[a.preset]
    for k in ("hidden", "mode", "quant", "sigma", "group", "dp_mode", "dropout", "local_steps", "rounds"):
        if getattr(a, k) is not None:
            grid[k] = getattr(a, k)

    grid.setdefault("clip_mult", [1.0])
    if a.clip_mult is not None:
        grid["clip_mult"] = [a.clip_mult]

    kept = []
    if a.rerun:
        with open(a.rerun, newline="") as fh:
            old = list(csv.DictReader(fh))
        kept = [r for r in old if not _affected(_from_row(r))]
        redo = [_from_row(r) for r in old if _affected(_from_row(r))]
        if a.clip_mult is not None:
            redo = [replace(c, dp_clip_mult=a.clip_mult) for c in redo]
        a.dataset, a.data_dir = old[0]["dataset"], old[0]["data_dir"]

    load(a.dataset, a.data_dir)  # download once, before forking workers

    axes = ("hidden", "mode", "quant", "sigma", "group", "dp_mode", "dropout", "local_steps", "clip_mult")
    cfgs = []
    for s in range(a.seeds):
        for vals in itertools.product(*(grid[k] for k in axes)):
            d = dict(zip(axes, vals))
            if d["dp_mode"] == "distributed" and (d["group"] <= 1 or d["sigma"] <= 0):
                continue
            cfgs.append(Config(dataset=a.dataset, data_dir=a.data_dir, seed=s, hidden=d["hidden"], mode=d["mode"],
                               quant=d["quant"], dp_sigma=d["sigma"], group=d["group"], dp_mode=d["dp_mode"],
                               dropout=d["dropout"], local_steps=d["local_steps"], batch=a.batch,
                               rounds=grid["rounds"], attack=a.attack, ig_max_obs=a.ig_max_obs, phy=a.phy,
                               dp_clip_mult=d["clip_mult"]))
    tag = a.preset or "custom"
    if a.rerun:
        cfgs = redo
        tag = os.path.basename(a.rerun).split("_")[0] + "-fixed"
        print(f"rerun: {len(redo)} affected, {len(kept)} rows copied unchanged")
    out = a.out or os.path.join("results", f"{tag}_{a.dataset}_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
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
                print(f"[{i}/{len(cfgs)}] h={c.hidden} {c.mode} {c.quant} sigma={c.dp_sigma}({c.dp_mode}) "
                      f"group={c.group} drop={c.dropout} steps={c.local_steps} seed={c.seed}: "
                      f"acc={r['acc_final']:.3f} reid(best)={r['best_reid_frac']:.2f} "
                      f"E={r['mcu_energy_mJ']:.2f}mJ RAM={r['mcu_ram_bytes'] / 1024:.0f}KB")
            except Exception:
                failed += 1
                print(f"[{i}/{len(cfgs)}] FAILED {c}")
                traceback.print_exc()
    if failed and a.rerun:
        out = out.replace(".csv", "_INCOMPLETE.csv")
    rows += kept
    cols = sorted({k for r in rows for k in r})
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"done in {time.time() - t0:.0f}s, {len(rows) - len(kept)} ok, {failed} failed -> {out}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
