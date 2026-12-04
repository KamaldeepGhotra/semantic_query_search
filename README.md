# Semantic Query Search: reproducing ThalamusDB

COMPSCI 4411/9538 final project, group 1. Topic: semantic query processing with LLMs and multimodal models.

This repository reproduces the experiments of *ThalamusDB: Approximate Query Processing on Multi-Modal Data*
(Jo and Trummer, SIGMOD 2024) on all three of the paper's benchmarks: Craigslist (images and text), YouTube
(audio and text), and Netflix (text). The zero-shot models from the paper (CLIP, Sentence-BERT, and an audio
retrieval model) are replaced by Gemma models that run locally on Apple Silicon. Everything else follows the
paper: the same queries, the same six constraint settings, the same baselines, and the authors' own ThalamusDB code.

The paper-vs-ours comparison is in [`analysis/results.md`](analysis/results.md), and a write-up for the final
report is in [`REPORT_SUMMARY.md`](REPORT_SUMMARY.md).

## Layout

| Path | Contents |
|---|---|
| `scoring/` | Gemma zero-shot scorer and scripts that score every item of every benchmark predicate once. |
| `tdb/` | The authors' ThalamusDB v1 code (MIT, see `tdb/LICENSE-thalamusdb`), adapted to read cached Gemma scores, plus the benchmark driver and the ABAE baseline. |
| `analysis/` | `analyze.py` turns the result CSVs into every figure and table claim; the output is `results.md`. `netflix_label_agreement.py` and `audio_voices_check.py` check Gemma against human labels: the `review_label` column of the authors' `movies_with_reviews.csv` (which ThalamusDB never sees), and the AudioCaps captions. |
| `data/scores/` | Gemma score caches (`idx`, `score`, `latency` per item), so the experiments can be rerun without a GPU. |
| `logs/*.csv` | Raw per-run results (one row per query, configuration and method). |

## How it works

**Scores.** For an item (text, image or audio clip) and a predicate, the score is
`logit("Yes") - logit("No")` from Gemma's answer to *"Does the following text describe the image/audio clip/match
the description …? Answer Yes or No."* ThalamusDB only needs a monotone similarity score and a threshold, so this
plugs into its threshold-calibration design unchanged.

**Models.**

- Gemma 3 4B (`mlx-community/gemma-3-4b-it-bf16`) for text and images.
- Gemma 3n E4B (`mlx-community/gemma-3n-E4B-it-4bit`) for audio.
- Both run with `mlx-vlm` on an M5 Pro MacBook with 24 GB of RAM.

**Simulated user labels.** An item satisfies a predicate if and only if its Gemma score is at least 0, which is
the model's own Yes/No decision boundary. The paper used per-predicate thresholds on CLIP/BERT scores that the
authors set by hand.

**Runtime.** Every item is scored once, ahead of time, and the measured latency is stored. During the experiments,
a virtual clock (`tdb/simclock.py`) adds the cached latency of each item ThalamusDB chooses to evaluate. As a
result, runtimes, runtime constraints and optimizer decisions behave as if Gemma were running live. SQL and
optimizer time is measured for real.

**Methods.** These use the authors' names.

| Name | What it is |
|---|---|
| `local` | ThalamusDB. |
| `naive` | Exact processing; this stands in for MindsDB. |
| `ordered` | +Ordered. |
| `random` | +Approx. |
| ABAE | Reimplemented in `tdb/abae_baseline.py`, because the authors' ABAE adapter was not released. |

## Reproducing

### 1. Environments (Python 3.14)

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-scoring.txt
python3 -m venv .venv-tdb && .venv-tdb/bin/pip install -r requirements-tdb.txt
```

### 2. Datasets (git-ignored, about 50 GB)

These are the same sources the authors use.

```bash
# Craigslist images and tables (authors' Google Drive link from the ThalamusDB README), into data/craigslist/
gdown 1iy_H4jjeDDnDHY1wi1l6A6THodB2ShFY
# Netflix ratings, 2.7 GB, into data/netflix/
gdown 11lfRbEtJbdot_G3Qlr3lb-85ZYTrbC3c
# AudioCaps clips for YouTube (Hugging Face mirror of the AudioCaps waveforms), then convert to 16 kHz FLAC
hf download OpenSound/AudioCaps --repo-type dataset --local-dir data/audiocaps_parquet
.venv/bin/python scoring/prepare_audio.py data/audiocaps_parquet/data data/youtube/audio
```

The CSV files (`furnitures.csv`, `imgs.csv`, `movies_with_reviews.csv`, `youtube.csv`) come from the authors'
repository (`https://github.com/saehanjo/thalamusdb`).

### 3. Models

```bash
hf download mlx-community/gemma-3-4b-it-bf16 --local-dir models/gemma-3-4b-it-bf16
hf download mlx-community/gemma-3n-E4B-it-4bit --local-dir models/gemma-3n-E4B-it-4bit
```

### 4. Scoring

Skip this step if you only want to rerun the experiments: the caches are already in `data/scores/`.

```bash
bash scoring/run_queue_cn.sh      # Netflix reviews, Craigslist titles, 7 Craigslist image predicates
bash scoring/run_queue_y.sh       # YouTube descriptions and audio
```

### 5. Experiments and analysis

```bash
bash tdb/run_cn_experiments.sh    # Craigslist and Netflix: main benchmark, ablations, Fig. 8 grid, ABAE
bash tdb/run_fig11.sh             # Fig. 11 selectivity study (Craigslist)
bash tdb/run_y_experiments.sh     # YouTube: main benchmark, ablations, Fig. 8 grid, ABAE
.venv-tdb/bin/python analysis/analyze.py   # writes analysis/results.md
.venv-tdb/bin/python analysis/netflix_label_agreement.py   # Gemma vs the IMDb review_label column
.venv-tdb/bin/python analysis/audio_voices_check.py        # Gemma 3n "voices" vs AudioCaps captions
```

## Extension A baseline: bounds against external labels (Netflix)

Elsewhere in this repo the truth is Gemma's own yes/no, so Gemma is never wrong. `tdb/replay_bounds.py` replays
unmodified ThalamusDB (`local` optimizer, simulated feedback still from Gemma score >= 0) on the 10 Netflix
queries. It scores the bounds against human labels instead (by default the `review_label` column of the authors'
`movies_with_reviews.csv`, which Gemma matches 90.7% of the time; see `analysis/netflix_label_agreement.py`), and makes no model calls: everything
comes from `data/scores/`. Each run shuffles the item order, because ThalamusDB's uniform sampling walks item ids
in order.

```bash
cd tdb
../.venv-tdb/bin/python replay_bounds.py --runs 20                  # human review_label (default)
# Other labels: CSV with item_id,label (item_id = row position in movies_with_reviews.csv; --key movieid works).
../.venv-tdb/bin/python labels.py --check ../data/labels/LABELS.csv
# Controlled test: synthetic placeholder (Gemma yes/no with seeded flips). NOT real labels.
../.venv-tdb/bin/python labels.py --placeholder --fp 0.3 --fn 0
../.venv-tdb/bin/python replay_bounds.py --labels ../data/labels/netflix_labels_PLACEHOLDER.csv
```

Outputs go to `logs/replay_<out>_{stops,curve,summary}.csv`:

- `coverage_ext` is the share of runs where the external-label truth lies in the bounds at ThalamusDB's stop.
- `coverage_gemma` is the same against Gemma's labels, as a sanity check; it should be about 1.
- `width_rel` is (u - l)/(u + l) and `width_abs` is u - l.
- `model_calls` counts the items scored, including profiling.
- For the LIMIT query, `limit_precision_ext` is the share of returned rows that are truly positive.

Any label file with `PLACEHOLDER` in its name triggers a warning banner and sets `labels_placeholder=True` in
every output row.

## Changes to the authors' code

The changes in `schema.py` are marked with `added` comments.

- `nlfilter.py`: the CLIP/BERT/audio processors are replaced by `CachedProcessor`, which reads Gemma score caches
  and advances the virtual clock.
- `nldbs.py`: a new data loader for the local file layout. Unused `neighborhood_u` and `url_u` columns are dropped.
- `schema.py`: extra result fields are logged (bounds, LIMIT rows for F1, post-processing counts), and a guard is
  added in `run_baseline_ordered` for single-predicate joins, which raised `IndexError`.
- `optimizer.py`: `cur_cost` and `cur_error` are now assigned before the runtime-constraint `break`. Without this,
  `UnboundLocalError` is raised when preprocessing alone exceeds the runtime budget.
- The `streamlit` import is removed from `schema.py` and `nlfilter.py`.

Added for Extension A. The first fix applies always. The other two apply only with `config_tdb.FIXES`
(`replay_bounds.py --fixes`, also implied by `--variant-b`), so plain ThalamusDB is otherwise unchanged:

- **Deterministic ordered processing (always on).** `schema.py` `get_sql_sids` used
  `SELECT DISTINCT sid ... ORDER BY rating`. DuckDB runs that as `GROUP BY sid` with an arbitrary `first(rating)`
  per movie, so identical runs scored different movies, and Netflix sum/avg bounds changed from run to run.
  It now orders by the item's `max` (descending) or `min` (ascending) value, then by `sid`.
- **Stop condition (`FIXES`).** Under an error target that can't be reached, the process loop switched to the
  greedy optimizer and kept going.
  - `optimizer.optimize` failed `assert len(possible_actions) > 0` once nothing was left.
  - The local-search sequence builder kept adding feedback actions until `pow(2, feedback_cnt)` overflowed.
  - Now `optimize` returns no actions, and the loop stops on that or after 10 actions that change nothing.
  - The sequence builder stops when no action lowers the estimated error, and the split exponent is capped.
  - Each run records `target_met` and `stop_reason`.
- **Exact AVG bounds (`FIXES`).** `query_to_compute_error` used (sum_L / count_U, sum_U / count_L).
  - That is loose, valid only for non-negative values, and can leave [min, max]: it gave an average rating
    of 6.25 under Variant B.
  - Its swap branch also exchanged the counts along with the sums.
  - For a single NL predicate, it now computes the exact range over every S with L ⊆ S ⊆ U
    (`schema.exact_avg_bounds`, from a value histogram of U \ L, `query.to_undecided_hist_sql`).
  - The optimizer's AVG error *estimate* (`optimizer.bounds_agg`) is unchanged.
- **Variant B (`config_tdb.VARIANT_B`, off by default).** Each processed item also gets a second-scorer check
  (`data/scores/<task>.<SECOND_SCORER>.parquet`, SST-2 by default; see `scoring/score_netflix_second.py`).
  - Items where Gemma (score ≥ 0) and the second scorer disagree are *disputed*: false in the lower bound and
    true in the upper bound.
  - This touches `nlfilter.py` (`compute_second` and the t/f/u sets), `schema.py` (a `disputed` column),
    `query.py` (the bound predicates) and `nldbs.py` (loading the cache).
