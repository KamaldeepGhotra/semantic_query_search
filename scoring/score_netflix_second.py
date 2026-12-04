"""Second, Gemma-independent scorers for the Netflix 'positive' predicate (Extension A, Variant B).

Writes data/scores/netflix_review_positive.<name>.parquet with columns idx, score, latency, in the same
idx order as the Gemma cache (items.netflix_reviews()). score is a signed margin: yes iff score >= 0.

  sbert: all-MiniLM-L6-v2, cos(review, POS) - cos(review, NEG)
  sst2:  distilbert-base-uncased-finetuned-sst-2-english, logit(positive) - logit(negative)

Usage (from the repo root, in .venv-tdb):
  .venv-tdb/bin/python scoring/score_netflix_second.py [--scorers sbert sst2] [--batch 64]
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import items

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/scores"
TASK = "netflix_review_positive"
POS, NEG = "This is a positive review.", "This is a negative review."


def device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def score_sbert(texts, batch):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device())
    anchors = model.encode([POS, NEG], normalize_embeddings=True)
    scores, lat = np.empty(len(texts)), np.empty(len(texts))
    for i in range(0, len(texts), batch):
        t0 = time.perf_counter()
        emb = model.encode(texts[i:i + batch], normalize_embeddings=True, batch_size=batch)
        sims = emb @ anchors.T
        scores[i:i + batch] = sims[:, 0] - sims[:, 1]
        lat[i:i + batch] = (time.perf_counter() - t0) / len(emb)
    return scores, lat


def score_sst2(texts, batch):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    name = "distilbert-base-uncased-finetuned-sst-2-english"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).to(device()).eval()
    pos, neg = model.config.label2id["POSITIVE"], model.config.label2id["NEGATIVE"]
    scores, lat = np.empty(len(texts)), np.empty(len(texts))
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            t0 = time.perf_counter()
            enc = tok(texts[i:i + batch], truncation=True, max_length=512, padding=True, return_tensors="pt").to(device())
            logits = model(**enc).logits.float().cpu().numpy()
            scores[i:i + batch] = logits[:, pos] - logits[:, neg]
            lat[i:i + batch] = (time.perf_counter() - t0) / len(logits)
    return scores, lat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scorers", nargs="+", default=["sbert", "sst2"], choices=["sbert", "sst2"])
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()
    texts = items.netflix_reviews()
    print(f"{len(texts)} reviews, device={device()}")
    for name in args.scorers:
        t0 = time.time()
        scores, lat = {"sbert": score_sbert, "sst2": score_sst2}[name](texts, args.batch)
        path = OUT / f"{TASK}.{name}.parquet"
        pd.DataFrame({"idx": np.arange(len(texts)), "score": scores, "latency": lat}).to_parquet(path, index=False)
        print(f"{name}: wrote {path} in {time.time() - t0:.0f}s (mean latency {lat.mean() * 1000:.2f} ms/item)")


if __name__ == "__main__":
    main()
