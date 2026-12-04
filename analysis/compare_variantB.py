"""Side-by-side comparison of plain ThalamusDB, the fixes alone, and Variant B on Netflix (Extension A).

Reads logs/replay_netflix_{baseline_det,fixes,variantB}_stops.csv (same 20 shuffles and seeds) and writes
logs/replay_netflix_compare.csv plus a markdown table on stdout. Truth = human review_label.

Usage: .venv-tdb/bin/python analysis/compare_variantB.py
"""

from pathlib import Path

import pandas as pd

LOGS = Path(__file__).resolve().parent.parent / "logs"
RUNS = {"base": "baseline_det", "fix": "fixes", "B": "variantB"}
QUERY_ORDER = ["count(*)", "sum(rating)", "avg(rating)", "min(rating)", "max(rating)", "limit10"]


def per_run(name):
    d = pd.read_csv(LOGS / f"replay_netflix_{name}_stops.csv")
    g = d.groupby(["query", "config"])
    out = pd.DataFrame({
        "runs": g.size(),
        "cov": g["covered_ext"].apply(lambda s: s.dropna().astype(bool).sum()),
        "w_med": g["width_rel"].median(),
        "w_p90": g["width_rel"].quantile(0.9),
        "gemma_calls": g["model_calls"].mean(),
        "second_calls": g["second_calls"].mean() if "second_calls" in d else 0.0,
        "lim_prec": g["limit_precision_ext"].mean(),
        "target_met": g["target_met"].mean() if "target_met" in d else float("nan"),
    })
    return out


def main():
    parts = {k: per_run(v) for k, v in RUNS.items()}
    runs = parts["base"]["runs"]
    for k in ("fix", "B"):  # same queries, configs and number of shuffles
        assert (parts[k]["runs"] == runs).all(), f"{k} has a different number of runs"
    t = pd.concat({k: p.drop(columns="runs") for k, p in parts.items()}, axis=1)
    t.columns = [f"{m}_{k}" for k, m in t.columns]
    t.insert(0, "runs", runs)
    t = t.reset_index()
    t["query"] = pd.Categorical(t["query"], QUERY_ORDER, ordered=True)
    t = t.sort_values(["query", "config"]).reset_index(drop=True)
    t.to_csv(LOGS / "replay_netflix_compare.csv", index=False)

    def f(x, nd=3):
        return "–" if pd.isna(x) else f"{x:.{nd}g}"

    print("| Query | Setting | Coverage base / fixes / B | Width median base / fixes / B | Width p90 base / fixes / B "
          "| Gemma calls base / fixes / B | SST-2 calls (B) | Target met B | LIMIT precision base / B |")
    print("|---|---|---|---|---|---|---|---|---|")
    for _, r in t.iterrows():
        n = int(r["runs"])
        lim = r["query"] == "limit10"
        cov = "–" if lim else " / ".join(f"{int(r[f'cov_{k}'])}/{n}" for k in RUNS)
        wm = "–" if lim else " / ".join(f(r[f"w_med_{k}"]) for k in RUNS)
        wp = "–" if lim else " / ".join(f(r[f"w_p90_{k}"]) for k in RUNS)
        calls = " / ".join(f"{r[f'gemma_calls_{k}']:,.0f}" for k in RUNS)
        prec = " / ".join(f(r[f"lim_prec_{k}"]) for k in ("base", "B")) if lim else "–"
        print(f"| {r['query']} | {r['config']} | {cov} | {wm} | {wp} | {calls} | {r['second_calls_B']:,.0f} "
              f"| {f(r['target_met_B'], 2)} | {prec} |")
    print(f"\nwrote {LOGS / 'replay_netflix_compare.csv'}")


if __name__ == "__main__":
    main()
