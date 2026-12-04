"""One command: rerun every config affected by the fixes, analyze, and zip the results.

  python experiments/run_fixed.py

Affected = last_layer (new attack) or dp_sigma > 0. DP configs are run at ALL clip
multipliers (1, 3, 10) and all are reported, so no setting is picked on test accuracy.
Unaffected rows are copied from the original CSVs. Finished sweeps are skipped on a rerun.
"""
from __future__ import annotations

import csv
import os
import sys
import traceback
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))

import analyze  # noqa: E402
from fedpriv.data import load  # noqa: E402
from run_sweep import _affected, _from_row, _job  # noqa: E402

ORIGINALS = {  # main must be first: it supplies the baselines
    "main": "results/main_uci_har_20261202_221515.csv",
    "dpmode": "results/dpmode_uci_har_20261203_004040.csv",
    "dropout": "results/dropout_uci_har_20261203_005550.csv",
    "localsteps": "results/localsteps_uci_har_20261203_010344.csv",
}
CLIP_MULTS = [1.0, 3.0, 10.0]


def sweep(name: str, old_path: str, out: str) -> None:
    with open(old_path, newline="") as fh:
        old = list(csv.DictReader(fh))
    rows, cfgs = [], []
    for r in old:
        c = _from_row(r)
        if not _affected(c):
            rows.append(r)
        elif c.dp_sigma > 0:
            cfgs += [replace(c, dp_clip_mult=m) for m in CLIP_MULTS]
        else:
            cfgs.append(c)
    load(cfgs[0].dataset, cfgs[0].data_dir)
    print(f"== {name}: {len(cfgs)} runs, {len(rows)} rows copied unchanged", flush=True)
    failed = 0
    with ProcessPoolExecutor() as ex:
        futs = {ex.submit(_job, c): c for c in cfgs}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                rows.append(f.result())
                print(f"[{name} {i}/{len(cfgs)}] ok", flush=True)
            except Exception:
                failed += 1
                print(f"[{name} {i}/{len(cfgs)}] FAILED {futs[f]}")
                traceback.print_exc()
    if failed:
        sys.exit(f"{name}: {failed} runs failed, see the errors above. Nothing was written for this sweep.")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    os.chdir(ROOT)
    main_out = "results/main_fixed.csv"
    for name, old_path in ORIGINALS.items():
        out = f"results/{name}_fixed.csv"
        if os.path.exists(out):
            print(f"== {name}: {out} already exists, skipping")
        else:
            sweep(name, old_path, out)
        analyze.main([out], [] if name == "main" else [main_out])
    with zipfile.ZipFile("fixed_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir("results")):
            if "_fixed" in f:
                z.write(os.path.join("results", f))
    print("\nDONE. Send back: fixed_results.zip")


if __name__ == "__main__":
    main()
