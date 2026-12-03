"""How often Gemma's "positive review" decision matches the human sentiment labels on Netflix.

Ground truth is the `review_label` column (1 = positive, 0 = negative) of the authors'
data/netflix/movies_with_reviews.csv. ThalamusDB never sees this column: tdb/nldbs.py drops it.
Gemma calls a review positive when its cached score is >= 0, the same rule used for simulated labels.

Usage: python analysis/netflix_label_agreement.py [DATA_DIR]   (default: data/)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
data = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data"

movies = pd.read_csv(data / "netflix/movies_with_reviews.csv")
scores = pd.read_parquet(ROOT / "data/scores/netflix_review_positive.parquet").sort_values("idx")
assert (scores["idx"].to_numpy() == np.arange(len(movies))).all(), "score cache does not match the CSV rows"

truth = movies["review_label"].to_numpy().astype(int)
pred = (scores["score"].to_numpy() >= 0).astype(int)

tp = int(((pred == 1) & (truth == 1)).sum())
tn = int(((pred == 0) & (truth == 0)).sum())
fp = int(((pred == 1) & (truth == 0)).sum())
fn = int(((pred == 0) & (truth == 1)).sum())

print(f"reviews:           {len(truth)} ({truth.sum()} positive, {len(truth) - truth.sum()} negative)")
print(f"agreement:         {(tp + tn) / len(truth):.4f}")
print(f"precision (pos):   {tp / (tp + fp):.4f}")
print(f"recall (pos):      {tp / (tp + fn):.4f}")
print(f"confusion matrix:  TP={tp} FP={fp} FN={fn} TN={tn}")
