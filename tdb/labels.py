"""External (non-Gemma) labels for Netflix reviews, for Extension A (error-aware bounds).

Default source: the `review_label` column (1 = positive, 0 = negative) of the authors'
data/netflix/movies_with_reviews.csv, i.e. the human labels analysis/netflix_label_agreement.py uses.
tdb/nldbs.py drops that column, so ThalamusDB never sees it. Pass `review_label` as the path to use it.

Other label files: CSV with columns item_id,label (label in {0, 1}, 1 = positive review).
item_id is the score-cache idx (row position in movies_with_reviews.csv, the value nldbs.py
gives featured_review_u) by default, or the movieid with --key movieid.

  python labels.py --placeholder [--fp 0.1 --fn 0.1 --seed 0]   # synthetic labels for testing
  python labels.py --from-csv-column review_label               # export a column of movies_with_reviews.csv
  python labels.py --check PATH [--key movieid]                 # validate a label file
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scoring"))

SCORE_CACHE = ROOT / "data/scores/netflix_review_positive.parquet"
LABEL_DIR = ROOT / "data/labels"
PLACEHOLDER_PATH = LABEL_DIR / "netflix_labels_PLACEHOLDER.csv"


def gemma_scores():
    df = pd.read_parquet(SCORE_CACHE).sort_values("idx")
    assert (df["idx"].to_numpy() == np.arange(len(df))).all(), "incomplete score cache"
    return df["score"].to_numpy()


def gemma_labels():
    """Gemma's own yes/no: what the repo used as ground truth so far."""
    return (gemma_scores() >= 0).astype(np.int8)


def is_placeholder(path):
    return "PLACEHOLDER" in Path(path).name


REVIEW_LABEL = "review_label"


def load_review_label():
    import items
    col = items.netflix_movies()[REVIEW_LABEL]
    n = len(gemma_scores())
    if len(col) != n or col.isna().any() or not col.isin([0, 1]).all():
        raise ValueError(f"{REVIEW_LABEL} must be a complete 0/1 column with {n} rows")
    return col.to_numpy().astype(np.int8)


def load_labels(path, key="idx"):
    """Return an int8 array indexed by score-cache idx (0..N-1). path == 'review_label' reads the authors' column."""
    if str(path) == REVIEW_LABEL:
        return load_review_label()
    n = len(gemma_scores())
    df = pd.read_csv(path)
    missing_cols = {"item_id", "label"} - set(df.columns)
    if missing_cols:
        raise ValueError(f"{path}: missing columns {sorted(missing_cols)}; expected item_id,label (got {list(df.columns)})")
    if key == "movieid":
        import items
        movieids = items.netflix_movies()["movieid"].to_numpy()
        pos = {m: i for i, m in enumerate(movieids)}
        if len(pos) != len(movieids):
            raise ValueError("movieid is not unique in movies_with_reviews.csv; use --key idx")
        unknown = [m for m in df["item_id"] if m not in pos]
        if unknown:
            raise ValueError(f"{path}: {len(unknown)} movieids not in movies_with_reviews.csv, e.g. {unknown[:10]}")
        df["item_id"] = df["item_id"].map(pos)
    elif key != "idx":
        raise ValueError(f"unknown key {key!r}")
    ids = df["item_id"].to_numpy()
    dup = pd.Series(ids)[pd.Series(ids).duplicated()].unique()
    if len(dup):
        raise ValueError(f"{path}: {len(dup)} duplicate item_ids, e.g. {list(dup[:10])}")
    out_of_range = ids[(ids < 0) | (ids >= n)]
    if len(out_of_range):
        raise ValueError(f"{path}: item_ids outside 0..{n - 1}, e.g. {list(out_of_range[:10])}")
    missing = np.setdiff1d(np.arange(n), ids)
    if len(missing):
        raise ValueError(f"{path}: {len(missing)} of {n} items have no label, e.g. {list(missing[:10])}")
    bad = df.loc[~df["label"].isin([0, 1]), "label"]
    if len(bad):
        raise ValueError(f"{path}: labels must be 0 or 1, got e.g. {list(bad.unique()[:10])}")
    labels = np.empty(n, dtype=np.int8)
    labels[ids] = df["label"].to_numpy()
    return labels


def write_placeholder(fp, fn, seed, path=PLACEHOLDER_PATH):
    """Gemma yes/no with seeded flips: a fraction fp of Gemma's yes become label 0 (Gemma false
    positives) and a fraction fn of Gemma's no become label 1 (Gemma false negatives)."""
    g = gemma_labels()
    rng = np.random.default_rng(seed)
    flip = np.where(g == 1, rng.random(len(g)) < fp, rng.random(len(g)) < fn)
    labels = np.where(flip, 1 - g, g).astype(np.int8)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"item_id": np.arange(len(g)), "label": labels}).to_csv(path, index=False)
    path.with_suffix(".README.txt").write_text(
        "SYNTHETIC PLACEHOLDER LABELS - NOT IMDb SENTIMENT LABELS.\n"
        "For pipeline testing only. Do not report results computed from this file.\n"
        f"Built from Gemma's yes/no (score >= 0) with seeded flips: fp={fp} (share of Gemma yes set to 0), "
        f"fn={fn} (share of Gemma no set to 1), seed={seed}.\n"
        f"Regenerate: cd tdb && python labels.py --placeholder --fp {fp} --fn {fn} --seed {seed}\n"
    )
    return g, labels


def summarize(labels):
    g = gemma_labels()
    fpr = ((g == 1) & (labels == 0)).sum() / max((labels == 0).sum(), 1)
    fnr = ((g == 0) & (labels == 1)).sum() / max((labels == 1).sum(), 1)
    print(f"items={len(labels)} positive={labels.mean():.4f} gemma_positive={g.mean():.4f} "
          f"gemma_agreement={(g == labels).mean():.4f} gemma_FPR={fpr:.4f} gemma_FNR={fnr:.4f}")


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--placeholder", action="store_true")
    mode.add_argument("--from-csv-column", metavar="COL")
    mode.add_argument("--check", metavar="PATH")
    ap.add_argument("--fp", type=float, default=0.10)
    ap.add_argument("--fn", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--key", choices=["idx", "movieid"], default="idx")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.placeholder:
        path = args.out or PLACEHOLDER_PATH
        if not is_placeholder(path):
            sys.exit("placeholder output filename must contain PLACEHOLDER")
        g, labels = write_placeholder(args.fp, args.fn, args.seed, path)
        print(f"wrote {path} (SYNTHETIC, not IMDb)")
        print(f"flipped: {((g == 1) & (labels == 0)).sum()} of {(g == 1).sum()} Gemma yes, "
              f"{((g == 0) & (labels == 1)).sum()} of {(g == 0).sum()} Gemma no")
        summarize(load_labels(path))
    elif args.from_csv_column:
        import items
        col = items.netflix_movies()[args.from_csv_column]
        print(f"{args.from_csv_column} values: {col.value_counts(dropna=False).to_dict()}")
        if col.isna().any() or not col.isin([0, 1]).all():
            sys.exit("column is not a complete 0/1 label; map it by hand")
        path = args.out or LABEL_DIR / f"netflix_labels_{args.from_csv_column}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"item_id": np.arange(len(col)), "label": col.astype(int)}).to_csv(path, index=False)
        print(f"wrote {path}")
        summarize(load_labels(path))
    else:
        summarize(load_labels(args.check, args.key))


if __name__ == "__main__":
    main()
