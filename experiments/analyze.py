"""Summarize one or more sweep CSVs: seed-averaged table, privacy-vs-cost Pareto front, plots.

  python experiments/analyze.py results/main_uci_har_*.csv
  python experiments/analyze.py results/dpmode_X.csv --baseline results/main_X.csv
Writes next to the first CSV:
  <name>_summary.csv   mean / std over seeds per config
  <name>_report.md     Pareto front (min energy for each privacy level) + headline tables
  <name>_map.png       privacy vs energy / accuracy / RAM
"""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

KEYS = ["hidden", "mode", "quant", "dp_sigma", "dp_mode", "group", "dropout", "local_steps", "batch", "dp_clip_mult"]
ACC_TOL = 0.05  # max accuracy drop vs. no defense for a config to count as "usable"
METRICS = ["acc_final", "best_reid_frac", "attack_reid_frac", "ig_reid_frac", "label_acc", "dp_epsilon",
           "bytes_up_per_client_round", "mcu_energy_mJ", "mcu_cpu_mJ", "mcu_tx_mJ", "mcu_rx_mJ",
           "mcu_cpu_s_39MHz", "mcu_ram_bytes", "mcu_fits_256KB", "h_reid_frac"]


def pareto(df, x, y):
    """Rows not dominated in (lower x, lower y)."""
    d = df.sort_values([x, y])
    keep, best = [], float("inf")
    for i, r in d.iterrows():
        if r[y] < best - 1e-12:
            keep.append(i)
            best = r[y]
    return d.loc[keep]


def main(paths, baseline_paths=()):
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    base_df = pd.concat([df] + [pd.read_csv(p) for p in baseline_paths], ignore_index=True)
    for d in (df, base_df):  # older CSVs lack the new columns
        if "dp_clip_mult" not in d:
            d["dp_clip_mult"] = 1.0
        d["dp_clip_mult"] = d["dp_clip_mult"].fillna(1.0)
    if "h_reid_frac" not in df:
        df["h_reid_frac"] = float("nan")
    src = ",".join(sorted(df["data_source"].unique()))
    df["mcu_fits_256KB"] = df["mcu_fits_256KB"].astype(str).str.lower().eq("true")
    g = df.groupby(KEYS, dropna=False)
    mean = g[METRICS].mean(numeric_only=True)
    std = g[METRICS].std(numeric_only=True).add_suffix("_std")
    n = g.size().rename("n_seeds")
    summ = pd.concat([mean, std, n], axis=1).reset_index()
    base = os.path.splitext(paths[0])[0]
    summ.to_csv(base + "_summary.csv", index=False)

    # accuracy drop vs. the same model/update style with no defense (sigma 0, no SecAgg)
    # baselines may come from --baseline CSVs (dpmode and dropout have none of their own); same seeds only
    nodef = base_df[(base_df["dp_sigma"] == 0) & (base_df["group"] == 1) & (base_df["local_steps"] == 1)
                    & (base_df["dropout"] == 0) & base_df["seed"].isin(df["seed"])]
    nodef = nodef.drop_duplicates(["hidden", "mode", "quant", "batch", "rounds", "seed"])
    bl = nodef.groupby(["hidden", "mode", "quant"])["acc_final"].mean()
    if summ.apply(lambda r: (r["hidden"], r["mode"], r["quant"]) not in bl.index, axis=1).any():
        print("WARNING: some configs have no no-defense baseline; pass --baseline <main csv>")
    summ["acc_drop"] = [bl.get((r.hidden, r.mode, r.quant), float("nan")) - r.acc_final for r in summ.itertuples()]
    summ.to_csv(base + "_summary.csv", index=False)
    fit = summ[summ["mcu_fits_256KB"] > 0.5]
    front = pareto(fit, "mcu_energy_mJ", "best_reid_frac")
    cols = KEYS[:6] + ["dp_clip_mult", "acc_final", "acc_drop", "best_reid_frac", "dp_epsilon", "mcu_energy_mJ", "mcu_ram_bytes"]
    with open(base + "_report.md", "w") as f:
        f.write(f"# Sweep report ({src})\n\n")
        if "synthetic" in src:
            f.write("**SYNTHETIC DATA: pipeline check only, not results.**\n\n")
        f.write(f"{len(df)} runs, {len(summ)} configs, seeds per config: {sorted(n.unique().tolist())}\n\n")
        f.write(f"Configs that do NOT fit 256 KB RAM: {int((summ['mcu_fits_256KB'] < 0.5).sum())}\n\n")
        f.write("## Pareto front (fits on the board): lowest attack success for a given energy\n\n")
        f.write(front[cols].round(4).to_markdown(index=False) + "\n\n")
        for q in (0.1, 0.01):
            ok = fit[(fit["best_reid_frac"] <= q) & (fit["acc_drop"] <= ACC_TOL)]
            if not len(ok):
                f.write(f"No config fits 256 KB with re-identification <= {q} and accuracy drop <= {ACC_TOL}.\n\n")
            else:
                best = ok.sort_values("mcu_energy_mJ").iloc[0]
                f.write(f"Cheapest config with re-identification <= {q}: "
                        + ", ".join(f"{k}={best[k]}" for k in KEYS[:6] + ["dp_clip_mult"])
                        + f" -> {best['mcu_energy_mJ']:.2f} mJ/round, acc {best['acc_final']:.3f} "
                        f"(drop {best['acc_drop']:.3f} <= {ACC_TOL})\n\n")
        f.write("## No-defense baselines\n\n")
        nd = summ[(summ["dp_sigma"] == 0) & (summ["group"] == 1)]
        f.write(nd[cols].round(4).to_markdown(index=False) + "\n")

    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    mk = {("full", "fp32"): "o", ("full", "int8"): "s", ("last_layer", "fp32"): "^", ("last_layer", "int8"): "D"}
    for (m, q), sub in summ.groupby(["mode", "quant"]):
        for a_, x in zip(ax, ["mcu_energy_mJ", "acc_final", "mcu_ram_bytes"]):
            sc = a_.scatter(sub[x], sub["best_reid_frac"], c=sub["dp_sigma"], s=20 + 12 * sub["group"],
                            marker=mk[(m, q)], cmap="viridis", vmin=0, vmax=summ["dp_sigma"].max() or 1,
                            edgecolor="k", linewidth=0.3, alpha=0.75, label=f"{m}/{q}")
    ax[0].plot(front["mcu_energy_mJ"], front["best_reid_frac"], "r-", lw=1, label="Pareto front")
    for a_, xl in zip(ax, ["energy per client per round (mJ, est.)", "final test accuracy",
                           "client RAM (bytes, measured)"]):
        a_.set_xlabel(xl)
        a_.set_ylabel("records re-identified (best attack)")
        a_.set_ylim(-0.05, 1.05)
        a_.grid(alpha=0.3)
    ax[0].set_xscale("log")
    ax[2].set_xscale("log")
    ax[2].axvline(256 * 1024, color="r", ls="--", lw=1)
    ax[2].text(256 * 1024, 0.5, " 256 KB", color="r")
    ax[0].legend(fontsize=7, title="marker size = SecAgg group", title_fontsize=7)
    fig.colorbar(sc, ax=ax, label="DP sigma", shrink=0.8)
    fig.suptitle(f"Privacy vs cost ({src}{' - SMOKE TEST ONLY' if 'synthetic' in src else ''})")
    fig.savefig(base + "_map.png", dpi=130, bbox_inches="tight")
    print(base + "_summary.csv\n" + base + "_report.md\n" + base + "_map.png")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    args = sys.argv[1:]
    cut = args.index("--baseline") if "--baseline" in args else len(args)
    main(args[:cut], args[cut + 1:])
