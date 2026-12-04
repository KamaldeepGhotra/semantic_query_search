"""Extension A baseline: do plain ThalamusDB's bounds contain the true answer under external labels?

Replays the unmodified ThalamusDB engine (local optimizer) on the Netflix queries, offline, from the
cached Gemma scores (no model or API calls). Simulated user feedback still answers from Gemma's own
yes/no (score >= 0), exactly as in run_benchmark.py. Only the truth used to score the bounds changes:
it comes from an external label file (item_id,label), e.g. IMDb sentiment labels.

Each run shuffles which movie gets which score-cache id, because ThalamusDB's "uniform" sampling walks
ids in order (nlfilter.py, NLFilter.update), so one fixed order would give a single trajectory.

  python replay_bounds.py --labels review_label        # human labels from movies_with_reviews.csv (default)
  python replay_bounds.py --labels ../data/labels/netflix_labels_PLACEHOLDER.csv
  python replay_bounds.py --labels LABELS.csv --key movieid --runs 20 --configs e0.05_w1 e0.1_w1 e0.5_w1

Outputs (logs/): replay_<out>_stops.csv (one row per query x config x run, at ThalamusDB's stop),
replay_<out>_curve.csv (one row per bound computation during the run), replay_<out>_summary.csv,
and replay_<out>_coverage.png if matplotlib is installed.
"""

import argparse
import contextlib
import datetime
import io
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import simclock

simclock.install()  # Before other imports capture time.time.

import config_tdb  # noqa: E402
import labels as ext  # noqa: E402
import nldbs  # noqa: E402
from benchmark import queries_netflix  # noqa: E402
from constraint import TDBConstraint  # noqa: E402
from query import NLQuery  # noqa: E402
from run_benchmark import CONSTRAINTS, GROUND_TRUTHS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
NL_COL, NL_TEXT = "featured_review_u", "positive"
EPS = 1e-9


def query_label(sql):
    if " limit " in sql:
        return "limit" + sql.rsplit(" limit ", 1)[1].strip()
    return sql.split("select ", 1)[1].split(" from ", 1)[0].strip()


def true_answer(nldb, query, label_by_sid, name):
    """Exact aggregate when the NL predicate is replaced by membership in the labelled-positive set."""
    nldb.con.register("_lab_df", pd.DataFrame({"sid": np.arange(len(label_by_sid)), "label": label_by_sid}))
    nldb.con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM _lab_df")
    nldb.con.unregister("_lab_df")
    sql = query.sql
    for arg_str in query.arg_strs:
        sql = sql.replace(arg_str, f"{NL_COL} IN (SELECT sid FROM {name} WHERE label = 1)")
    row = nldb.con.execute(sql).fetchall()[0]
    return [float(v) if v is not None else float("nan") for v in row]


def bound_stats(lus, truths):
    covered, w_abs, w_rel = [], [], []
    for (l, u), t in zip(lus, truths):
        l, u = float(l), float(u)
        tol = EPS * max(1.0, abs(t))
        covered.append(bool(l - tol <= t <= u + tol))
        w_abs.append(u - l)
        w_rel.append(0.0 if l == u else (1.0 if math.isnan((u - l) / (u + l)) else (u - l) / (u + l)))
    return all(covered), max(w_abs), max(w_rel)


def limit_precision(info, label_by_sid):
    rows, cols = info.get("rows_l"), info.get("cols_l")
    if not rows:
        return float("nan")
    j = cols.index(NL_COL)
    return float(np.mean([label_by_sid[int(r[j])] for r in rows]))


class Replayer:
    def __init__(self, labels_ext, verbose=False):
        self.verbose = verbose
        with self._quiet():
            self.nldb = nldbs.get_nldb_by_name("netflix")
        self.proc = self.nldb.get_col_by_name(NL_COL).processor
        self.orig_scores, self.orig_lat = (a.copy() for a in self.proc.caches[NL_TEXT])
        self.orig_second = tuple(a.copy() for a in self.proc.second[NL_TEXT]) if NL_TEXT in self.proc.second else None
        if config_tdb.VARIANT_B and self.orig_second is None:
            raise SystemExit(f"Variant B needs data/scores/netflix_review_positive.{config_tdb.SECOND_SCORER}.parquet")
        self.n = len(self.orig_scores)
        self.ext = labels_ext
        self.gemma = (self.orig_scores >= GROUND_TRUTHS[NL_TEXT]).astype(np.int8)
        self.cur_perm = np.arange(self.n)  # movie (original idx) i currently has sid cur_perm[i]
        self.state = {"calls": 0, "second_calls": 0, "disputed": 0, "curve": []}
        self._instrument()

    def _quiet(self):
        return contextlib.nullcontext() if self.verbose else contextlib.redirect_stdout(io.StringIO())

    def _instrument(self):
        orig_compute = self.proc.compute_scores

        def counted(text, idxs):
            out = orig_compute(text, idxs)
            self.state["calls"] += len(out)
            return out

        self.proc.compute_scores = counted
        orig_second = self.proc.compute_second

        def counted_second(text, idxs):
            out = orig_second(text, idxs)
            scores = self.proc.caches[text][0]
            self.state["second_calls"] += len(out)
            self.state["disputed"] += sum((scores[i] >= 0) != yes for i, yes in out.items())
            return out

        self.proc.compute_second = counted_second
        orig_bounds = self.nldb.query_to_compute_error

        def recorded(query, nl_filters, print_error=False, print_result=False, result_info=None):
            err, lus = orig_bounds(query, nl_filters, print_error=print_error, print_result=print_result,
                                   result_info=result_info)
            if not print_result:  # The final print_result call repeats the last step.
                fb = sum(result_info["feedback"]) if result_info else None
                self.state["curve"].append((self.state["calls"], self.state["second_calls"], self.state["disputed"],
                                            fb, err, list(lus)))
            return err, lus

        self.nldb.query_to_compute_error = recorded

    def set_permutation(self, perm):
        """Give movie i the score-cache id perm[i], in both the movies table and the processor."""
        self.nldb.con.register("_perm_df", pd.DataFrame({"old": self.cur_perm, "new": perm}))
        self.nldb.con.execute(f"UPDATE movies SET {NL_COL} = _perm_df.new FROM _perm_df WHERE movies.{NL_COL} = _perm_df.old")
        self.nldb.con.unregister("_perm_df")
        scores, lat = np.empty_like(self.orig_scores), np.empty_like(self.orig_lat)
        scores[perm], lat[perm] = self.orig_scores, self.orig_lat
        self.proc.caches[NL_TEXT] = (scores, lat)
        if self.orig_second is not None:
            m, l2 = np.empty_like(self.orig_second[0]), np.empty_like(self.orig_second[1])
            m[perm], l2[perm] = self.orig_second
            self.proc.second[NL_TEXT] = (m, l2)
        self.cur_perm = perm.copy()

    def by_sid(self, labels_by_idx):
        out = np.empty_like(labels_by_idx)
        out[self.cur_perm] = labels_by_idx
        return out

    def truths(self, query):
        """Truth is permutation-invariant; compute it under the current permutation. None for LIMIT queries."""
        if query.limit >= 0:
            return None, None
        return (true_answer(self.nldb, query, self.by_sid(self.ext), "_lab_ext"),
                true_answer(self.nldb, query, self.by_sid(self.gemma), "_lab_gemma"))

    def run(self, query, constraint, seed):
        random.seed(seed)  # Optimizer tie-breaking.
        self.state.update(calls=0, second_calls=0, disputed=0, curve=[])
        t0 = time.time()
        with self._quiet():
            info = self.nldb.run(query, constraint, GROUND_TRUTHS, "local")
        return info, time.time() - t0, list(self.state["curve"]), dict(self.state)


def summarize(stops):
    agg = stops[~stops["is_limit"]].groupby(["query", "config"], sort=False).agg(
        runs=("run", "size"),
        coverage_ext=("covered_ext", "mean"),
        coverage_gemma=("covered_gemma", "mean"),
        ever_uncovered_ext=("ever_uncovered_ext", "mean"),
        width_rel_median=("width_rel", "median"),
        width_rel_p90=("width_rel", lambda s: s.quantile(0.9)),
        width_abs_median=("width_abs", "median"),
        truth_ext=("truth_ext", "first"),
        truth_gemma=("truth_gemma", "first"),
        model_calls_mean=("model_calls", "mean"),
        model_calls_share=("model_calls_share", "mean"),
        second_calls_mean=("second_calls", "mean"),
        disputed_mean=("nr_disputed", "mean"),
        feedbacks_mean=("nr_feedbacks", "mean"),
        target_met=("target_met", "mean"),
    ).reset_index()
    lim = stops[stops["is_limit"]].groupby(["query", "config"], sort=False).agg(
        runs=("run", "size"),
        limit_precision_ext=("limit_precision_ext", "mean"),
        limit_precision_gemma=("limit_precision_gemma", "mean"),
        model_calls_mean=("model_calls", "mean"),
        model_calls_share=("model_calls_share", "mean"),
        second_calls_mean=("second_calls", "mean"),
        disputed_mean=("nr_disputed", "mean"),
        feedbacks_mean=("nr_feedbacks", "mean"),
    ).reset_index()
    return pd.concat([agg, lim], ignore_index=True)


def plot(stops, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping coverage plot")
        return
    s = stops[~stops["is_limit"]].groupby(["query", "config"]).agg(
        cov=("covered_ext", "mean"), w=("width_rel", "median")).reset_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    for q, g in s.groupby("query"):
        ax.plot(g["w"], g["cov"], marker="o", label=q)
    ax.set_xlabel("median relative bound width (u - l)/(u + l) at stop")
    ax.set_ylabel("coverage of external-label truth")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Plain ThalamusDB on Netflix: coverage vs width")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=ext.REVIEW_LABEL, type=Path,
                    help="'review_label' (authors' human labels, default) or a CSV with item_id,label")
    ap.add_argument("--key", choices=["idx", "movieid"], default="idx")
    ap.add_argument("--configs", nargs="+", default=["e0.05_w1", "e0.1_w1", "e0.5_w1"],
                    help=f"constraint names from run_benchmark.CONSTRAINTS: {' '.join(CONSTRAINTS)}")
    ap.add_argument("--runs", type=int, default=20, help="shuffles per query and config")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-queries", type=int, default=None)
    ap.add_argument("--out", default=None, help="default: netflix_baseline, or netflix_variantB with --variant-b")
    ap.add_argument("--variant-b", action="store_true", help="Variant B: disputed items (Gemma vs second scorer) widen bounds")
    ap.add_argument("--fixes", action="store_true", help="stop-condition and exact-AVG fixes (implied by --variant-b)")
    ap.add_argument("--second-scorer", default=config_tdb.SECOND_SCORER, help="suffix of the second score cache")
    ap.add_argument("--verbose", action="store_true", help="show the engine's own prints")
    args = ap.parse_args()
    config_tdb.VARIANT_B = args.variant_b
    config_tdb.SECOND_SCORER = args.second_scorer
    config_tdb.FIXES = args.fixes or args.variant_b
    if args.out is None:
        args.out = "netflix_variantB" if args.variant_b else ("netflix_fixes" if args.fixes else "netflix_baseline")

    placeholder = ext.is_placeholder(args.labels)
    if placeholder:
        print("!" * 78 + "\n!! PLACEHOLDER LABELS: synthetic, NOT IMDb. Pipeline test only; do not report.\n" + "!" * 78)
    labels_ext = ext.load_labels(args.labels, args.key)
    ext.summarize(labels_ext)

    with contextlib.redirect_stdout(io.StringIO()):
        sqls = queries_netflix()[: args.max_queries]
    rp = Replayer(labels_ext, args.verbose)
    with rp._quiet():
        queries = [(sql, NLQuery(sql)) for sql in sqls]
    truths = {sql: rp.truths(q) for sql, q in queries}
    for sql, (t_ext, t_gem) in truths.items():
        print(f"truth ext={t_ext} gemma={t_gem} | {query_label(sql)}")

    out_stops = ROOT / "logs" / f"replay_{args.out}_stops.csv"
    out_curve = ROOT / "logs" / f"replay_{args.out}_curve.csv"
    for p in (out_stops, out_curve):
        p.unlink(missing_ok=True)
    common = {"labels_file": args.labels.name, "labels_placeholder": placeholder,
              "variant_b": args.variant_b, "fixes": config_tdb.FIXES, "second_scorer": args.second_scorer if args.variant_b else None}
    rng = np.random.default_rng(args.seed)
    perms = [rng.permutation(rp.n) for _ in range(args.runs)]

    for r, perm in enumerate(perms):
        rp.set_permutation(perm)
        lab_ext_sid, lab_gem_sid = rp.by_sid(labels_ext), rp.by_sid(rp.gemma)
        for cfg in args.configs:
            constraint = TDBConstraint(*CONSTRAINTS[cfg])
            for sql, query in queries:
                info, wall, curve, st = rp.run(query, constraint, args.seed * 100003 + r)
                calls = st["calls"]
                t_ext, t_gem = truths[sql]
                is_limit = query.limit >= 0
                curve_rows, ever_uncovered = [], False
                for step, (c, c2, nd, fb, err, lus) in enumerate(curve):
                    cov_e, w_abs, w_rel = (None, None, None) if is_limit else bound_stats(lus, t_ext)
                    cov_g = None if is_limit else bound_stats(lus, t_gem)[0]
                    ever_uncovered |= cov_e is False
                    curve_rows.append({**common, "query": query_label(sql), "config": cfg, "run": r, "step": step,
                                       "model_calls": c, "second_calls": c2, "nr_disputed": nd, "nr_feedbacks": fb, "error": err, "lus": str(lus),
                                       "covered_ext": cov_e, "covered_gemma": cov_g,
                                       "width_abs": w_abs, "width_rel": w_rel})
                lus = info["lus"]
                if is_limit:
                    cov_e = cov_g = w_abs = w_rel = None
                    prec_e, prec_g = limit_precision(info, lab_ext_sid), limit_precision(info, lab_gem_sid)
                else:
                    cov_e, w_abs, w_rel = bound_stats(lus, t_ext)
                    cov_g = bound_stats(lus, t_gem)[0]
                    prec_e = prec_g = None
                row = {**common, "timestamp": str(datetime.datetime.now()), "query": query_label(sql), "config": cfg,
                       "constraint": str(constraint), "run": r, "is_limit": is_limit, "sql": sql, "lus": str(lus),
                       "truth_ext": None if is_limit else t_ext[0], "truth_gemma": None if is_limit else t_gem[0],
                       "covered_ext": cov_e, "covered_gemma": cov_g, "ever_uncovered_ext": ever_uncovered,
                       "width_abs": w_abs, "width_rel": w_rel, "error": info["error"],
                       "limit_precision_ext": prec_e, "limit_precision_gemma": prec_g,
                       "model_calls": calls, "model_calls_share": calls / rp.n,
                       "second_calls": st["second_calls"], "nr_disputed": st["disputed"],
                       "pct_processed": sum(info["processed"]), "nr_feedbacks": sum(info["feedback"]),
                       "nr_actions": info.get("nr_actions"), "target_met": info.get("target_met"),
                       "stop_reason": info.get("stop_reason"), "wall_s": wall}
                print(f"run {r} {cfg} {query_label(sql):12s} calls={calls:6d} fb={row['nr_feedbacks']:3d} "
                      f"lus={lus} ext_cov={cov_e} gemma_cov={cov_g} prec_ext={prec_e}", flush=True)
                pd.DataFrame([row]).to_csv(out_stops, mode="a", header=not out_stops.exists(), index=False)
                pd.DataFrame(curve_rows).to_csv(out_curve, mode="a", header=not out_curve.exists(), index=False)

    stops = pd.read_csv(out_stops)
    summary = summarize(stops)
    summary.insert(0, "labels_placeholder", placeholder)
    out_summary = ROOT / "logs" / f"replay_{args.out}_summary.csv"
    summary.to_csv(out_summary, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(summary.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print(f"wrote {out_stops}\nwrote {out_curve}\nwrote {out_summary}")
    plot(stops, ROOT / "logs" / f"replay_{args.out}_coverage.png")
    if placeholder:
        print("!! PLACEHOLDER LABELS: these numbers are a pipeline test, not results.")


if __name__ == "__main__":
    sys.exit(main())
