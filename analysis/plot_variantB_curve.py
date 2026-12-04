"""Coverage and bound width over the course of a query: plain ThalamusDB vs Variant B (Extension A, Netflix).

Reads logs/replay_netflix_{baseline_det,variantB}_curve.csv (one row per bound computation in each of the 20
shuffled runs) and plots, against Gemma calls so far:
  top:    share of runs whose current bounds contain the human-label (review_label) truth
  bottom: median relative width (u - l)/(u + l), with the 10th-90th percentile band
A run that has stopped keeps its final bounds. Writes logs/replay_netflix_sum_e005_curve.png.

Usage: .venv-tdb/bin/python analysis/plot_variantB_curve.py [--query "sum(rating)"] [--config e0.05_w1]
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LOGS = Path(__file__).resolve().parent.parent / "logs"
SERIES = [("baseline_det", "Plain ThalamusDB", "#257de0"), ("variantB", "Variant B (Gemma + SST-2)", "#f47230")]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def on_grid(curve, grid):
    """Per run, the state after the last bound computation at or before each grid point (NaN before the first)."""
    cov, wid, stops = [], [], []
    for _, r in curve.sort_values("step").groupby("run"):
        calls = r["model_calls"].to_numpy()
        pos = np.searchsorted(calls, grid, side="right") - 1
        ok = pos >= 0
        c = np.full(len(grid), np.nan)
        w = np.full(len(grid), np.nan)
        c[ok] = r["covered_ext"].astype(float).to_numpy()[pos[ok]]
        w[ok] = r["width_rel"].to_numpy()[pos[ok]]
        cov.append(c)
        wid.append(w)
        stops.append(calls[-1])
    return np.array(cov), np.array(wid), np.array(stops)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", default="sum(rating)")
    ap.add_argument("--config", default="e0.05_w1")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    target = float(args.config.split("_")[0][1:])
    out = LOGS / (args.out or f"replay_netflix_{args.query.split('(')[0]}_{args.config.split('_')[0].replace('.', '')}_curve.png")

    curves = {}
    for name, _, _ in SERIES:
        d = pd.read_csv(LOGS / f"replay_netflix_{name}_curve.csv")
        curves[name] = d[(d["query"] == args.query) & (d["config"] == args.config)]
    xmax = max(c["model_calls"].max() for c in curves.values())
    xmin = max(c["model_calls"].min() for c in curves.values())  # first bound computation (after profiling)
    grid = np.linspace(xmin, xmax, 400)

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6.6), sharex=True, gridspec_kw={"hspace": 0.12})
    for name, label, color in SERIES:
        cov, wid, stops = on_grid(curves[name], grid)
        n = cov.shape[0]
        share = np.nanmean(cov, axis=0)
        ax1.plot(grid, share, color=color, lw=2, label=label)
        final = int(np.nansum(cov[:, -1]))
        ax1.annotate(f"{final}/{n}", (grid[-1], share[-1]), xytext=(6, 0), textcoords="offset points",
                     va="center", color=INK, fontsize=10)
        ax2.fill_between(grid, np.nanpercentile(wid, 10, axis=0), np.nanpercentile(wid, 90, axis=0),
                         color=color, alpha=0.15, lw=0)
        ax2.plot(grid, np.nanmedian(wid, axis=0), color=color, lw=2, label=label)
        ax2.annotate(f"{np.nanmedian(wid[:, -1]):.3f}", (grid[-1], np.nanmedian(wid[:, -1])), xytext=(6, 0),
                     textcoords="offset points", va="center", color=INK, fontsize=10)
        print(f"{name}: final coverage {final}/{n}, median final width {np.nanmedian(wid[:, -1]):.4f}, "
              f"median stop at {np.median(stops):,.0f} Gemma calls")

    ax2.axhline(target, color=INK2, lw=1, ls="--")
    ax2.annotate(f"target {target:g}", (0, target), xytext=(4, 3), textcoords="offset points", color=INK2, fontsize=9)
    ax1.set_ylim(-0.03, 1.05)
    ax1.set_ylabel("Runs covering the human-label truth")
    ax1.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax2.set_ylim(0, 1.0)
    ax2.set_ylabel("Relative width (u − l)/(u + l)\nmedian, 10th–90th pct band")
    ax2.set_xlabel("Gemma calls so far (Variant B also makes the same number of SST-2 calls)")
    ax2.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    for ax in (ax1, ax2):
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlim(0, xmax * 1.0)
    ax1.legend(frameon=False, loc="lower left")
    fig.suptitle(f"Netflix {args.query}, error target {target:g}: bounds vs human labels, 20 shuffled runs",
                 x=0.07, ha="left", fontsize=11.5)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
