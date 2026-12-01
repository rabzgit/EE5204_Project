"""Privacy-vs-cost map from a sweep CSV.

  python experiments/plot_map.py results/sweep_uci_har_*.csv

Writes <csv>_map.png with three panels:
  attack success vs upload bytes, attack success vs test accuracy, attack success vs RAM estimate.
"""
from __future__ import annotations

import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main(path: str):
    rows = list(csv.DictReader(open(path)))
    f = lambda r, k: float(r[k])  # noqa: E731
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    styles = {("full", "fp32"): "o", ("full", "int8"): "s", ("last_layer", "fp32"): "^", ("last_layer", "int8"): "D"}
    sig = sorted({f(r, "dp_sigma") for r in rows})
    cmap = plt.get_cmap("viridis", max(len(sig), 2))
    for r in rows:
        mk = styles[(r["mode"], r["quant"])]
        c = cmap(sig.index(f(r, "dp_sigma")))
        size = 20 + 25 * int(r["group"])
        y = f(r, "attack_reid")
        for ax, xk in zip(axes, ["bytes_up_per_client_round", "acc_final", "ram_est_bytes"]):
            ax.scatter(f(r, xk), y, marker=mk, color=c, s=size, alpha=0.6, edgecolor="k", linewidth=0.4)
    axes[0].set_xscale("log")
    axes[2].set_xscale("log")
    axes[0].set_xlabel("upload per client per round (bytes)")
    axes[1].set_xlabel("final test accuracy")
    axes[2].set_xlabel("estimated client RAM (bytes)")
    axes[2].axvline(256 * 1024, color="r", ls="--", lw=1)
    axes[2].text(256 * 1024, 0.5, " 256 KB", color="r")
    for ax in axes:
        ax.set_ylabel("attack re-identification rate")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(alpha=0.3)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker=m, ls="", color="gray", label=f"{a}/{b}") for (a, b), m in styles.items()]
    h += [Line2D([], [], marker="o", ls="", color=cmap(i), label=f"DP sigma={s}") for i, s in enumerate(sig)]
    axes[0].legend(handles=h, fontsize=7, loc="best", title="marker size = SecAgg group", title_fontsize=7)
    src = rows[0].get("data_source", "?")
    fig.suptitle(f"Privacy vs cost ({src}{' - SMOKE TEST ONLY, not results' if src == 'synthetic' else ''})")
    fig.tight_layout()
    out = path.rsplit(".", 1)[0] + "_map.png"
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == "__main__":
    main(sys.argv[1])
