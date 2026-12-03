"""How well Gemma 3n's "voices" score matches the human AudioCaps captions on the YouTube benchmark.

There are no voice labels in the benchmark, so ground truth is derived from the AudioCaps captions:
a clip counts as containing voices if any of its captions matches VOICE_WORDS. This is a rough proxy,
and the keyword list is a choice; edit it and rerun to see how sensitive the numbers are.

Reports the share of clips Gemma says contain voices (score >= 0), the share whose captions mention
voices, agreement, and ROC AUC of the raw score against the caption labels, over all scored clips.

Usage: python analysis/audio_voices_check.py [DATA_DIR]   (default: data/)
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent.parent
data = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data"

VOICE_WORDS = re.compile(
    r"\b(?:speak|speaks|speaking|speech|talk|talks|talking|voice|voices|narrat\w*|conversation|chatter\w*|"
    r"shout\w*|yell\w*|whisper\w*|sing|sings|singing|laugh\w*|says|saying)\b",
    re.IGNORECASE,
)

# Same row order as scoring/items.py youtube_table(): youtube.csv rows that have an extracted clip.
yt = pd.read_csv(data / "youtube/youtube.csv")
have = {p.stem for p in (data / "youtube/audio").glob("*.flac")}
yt = yt[yt["youtube_id"].isin(have)].drop_duplicates("youtube_id").reset_index(drop=True)

scores = pd.read_parquet(ROOT / "data/scores/youtube_audio_voices.parquet").sort_values("idx")
assert len(scores) == len(yt), "score cache does not match the YouTube rows"
score = scores["score"].to_numpy()

captions = pd.concat(
    pq.read_table(f, columns=["youtube_id", "caption"]).to_pandas()
    for f in sorted((data / "audiocaps_parquet/data").glob("*.parquet"))
)
voiced = captions.assign(v=captions["caption"].str.contains(VOICE_WORDS)).groupby("youtube_id")["v"].any()
truth = yt["youtube_id"].map(voiced).fillna(False).to_numpy().astype(bool)
pred = score >= 0

ranks = rankdata(score)
n_pos, n_neg = truth.sum(), (~truth).sum()
auc = (ranks[truth].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)

print(f"clips:                        {len(truth)}")
print(f"Gemma says voices (score>=0): {pred.mean():.4f}")
print(f"captions mention voices:      {truth.mean():.4f}")
print(f"agreement:                    {(pred == truth).mean():.4f}")
print(f"ROC AUC (score vs captions):  {auc:.4f}")
