# LeadX

[![PyPI](https://img.shields.io/pypi/v/leadx.svg)](https://pypi.org/project/leadx/)
[![CI](https://github.com/ponsatangput/leadx/actions/workflows/test.yml/badge.svg)](https://github.com/ponsatangput/leadx/actions/workflows/test.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Find rare events in millions of unlabeled records using just a small set of confirmed positives.**

LeadX is an open-source Python library for fraud investigation, customer discovery and lead expansion. It turns confirmed examples into ranked review queues using locality-sensitive hashing (LSH), random-projection trees and density-ratio scoring.

### Why LeadX?

- **Start with confirmed positives.** No labeled-negative set is needed in positive-unlabeled (PU) mode.
- **Build once, reuse many times.** Hash the population once; construct a new task head from a different set of seeds without rebuilding the backbone.
- **Scale on ordinary hardware.** Stream large feature tables and retain only the shortlist, rather than loading the entire population into memory.
- **Works alongside existing models.** Use LeadX as a standalone retrieval stage or as a candidate generator for an existing classifier.

### Performance at a glance

| Measured workload | Result |
|---|---|
| Build reusable backbone, 10M rows × 100 features | 51 seconds once |
| Construct a new task head on that backbone | ~0.04 seconds per task |
| Score the full cached population | ~31 seconds per task |
| Stream 10M rows × 150 features from Parquet | 11.3 GB → 1.9 GB peak RSS; 2.5× faster than whole-table scoring, identical scores |

These are measured laptop benchmarks, not hardware-independent guarantees. See [backbone benchmark](outputs/SCALE_VALIDATION_REPORT.md) and [streaming benchmark](outputs/STREAMING_SCALE_REPORT.md).

**Research preview (v0.5).** The strongest demonstrated advantage is efficient retrieval and reuse. Ranking quality depends on the dataset and seed regime; [benchmark results](#benchmarks-and-evidence) show where LeadX wins and where alternatives are stronger.

## How it works

A confirmed positive seed signals a region of interest. LeadX maps observations into multiple hash tables and assigns each bucket a smoothed density ratio:

`lift = P(bucket | confirmed positives) / P(bucket | population)`

Aggregating lift across tables creates an approximate soft-nearest-neighbour ranking. Bucket lookup and batch operations make the resulting architecture lightweight, and the cached geometry can be shared across different tasks.

## Install

```bash
pip install leadx
```

## Quickstart: rare-event retrieval

For a large unlabeled population, a small set of confirmed cases and a limited review budget:

```python
from leadx import LeadXClassifier

# all-numeric feature table (categoricals already encoded upstream) — the
# common case. rare_pu falls back to cat_engine="onehot" and tells you so.
m = LeadXClassifier(profile="rare_pu")
m.fit(X_train, y_train,                    # y = 1 confirmed fraud, 0 unlabeled
      sample_weight=w_train)               # optional: weight hard cases higher
queue = m.review_queue(X_next_week, frac=0.001)     # today's investigation list
```

If some columns really are high-cardinality IDs (account, merchant, device),
pass a dataframe and name them — MinHash gives Jaccard locality over them
instead of one-hot blow-up:

```python
m = LeadXClassifier(profile="rare_pu",
                    categorical_columns=["account_id", "merchant_id", "device"])
m.fit(df_train, y_train)
```

Select the configuration on a **later time window**, not by random CV:

```python
m.fit(X_week1, y_week1, eval_set=(X_week2, y_week2),
      param_grid={"n_bits": [8, 10, 12], "engine": ["hyperplane", "rpforest"]},
      eval_metric="recall@1000")     # also: recall@0.5%, precision@K, pr_auc, f1
```

Already running XGBoost? Try a **cascade**: LeadX shortlists the population and XGBoost re-ranks the candidates. An exploratory benchmark improved Recall@0.1% by 22.5% (6/6 folds at 1:1,000) against an untuned XGBoost; the accuracy gain is not yet established against a tuned model. The architectural benefit is that the second-stage classifier only scores the shortlist ([report](outputs/COMBINER_REPORT.md)).

```python
cand  = m.review_queue(X_next, k=10 * budget)          # LeadX over everything
queue = cand[np.argsort(-xgb.predict_proba(X_next[cand])[:, 1])[:budget]]
```

### When the population doesn't fit in RAM

Scoring a week of payments (hundreds of millions of rows) never needs the whole
table in memory. Fit the geometry on a **sample** of the background, then stream
the population past it — `chunk_rows` bounds peak memory, and `review_queue`
keeps only the shortlist rather than a score per row:

```python
import polars as pl
from leadx import LeadX

seeds = pl.scan_parquet("txn/week=*/*.parquet").filter(pl.col("is_fraud") == 1).collect()
bg    = pl.read_parquet(sorted(glob("txn/week=*/*.parquet"))[:25])   # a few partitions

model = LeadX(mode="pu", score_type="lift", agg="log", engine="rpforest").fit(
    seeds, background=bg)

idx, scores = model.top_k(pl.scan_parquet("txn/week=*/*.parquet"),
                          k=50_000, chunk_rows=1_000_000)
```

Measured on 10M × 150 features read from parquet: peak RSS **11.3 GB → 1.9 GB**
(−83%) with identical scores, and 2.5× faster (111k → 277k rows/s) because the
whole-table path spends its time under memory pressure. Peak stays flat as rows
grow — see [`STREAMING_SCALE_REPORT.md`](outputs/STREAMING_SCALE_REPORT.md).

Two things that bite at this size:

- Draw the background sample by reading **whole partitions**, not
  `scan_parquet(...).gather_every(k)` — the latter materialises every row first.
- `background_policy="refresh"` cannot stream (it re-estimates the denominator
  from the batch being scored, so it must see all rows at once); the API raises
  with that explanation rather than silently loading everything.

**Three things to know**

- `predict_proba` in PU mode is a **ranking score rescaled to [0, 1]**, not a
  calibrated probability — pass `prior=<prevalence>` for a SCAR-style
  `clip(prior * lift, 0, 1)`, or use `decision_function` (raw lift) for
  cascades and ensembles.
- `y == 0` means *unlabeled*, not *negative*.
- `sample_weight` weights the confirmed positives (the numerator); the
  background population still counts one row each.

Other conveniences: `predict`, `decision_function` (raw lift — use this for
cascades/ensembles), `feature_importances_`, `save_model`/`load_model`,
`get_params`/`set_params` (works inside scikit-learn pipelines), and
`background_policy="frozen"|"refresh"` to choose whether the density denominator
is fixed at fit time or re-estimated from each scored batch.

## Core API

```python
import polars as pl
from leadx import LeadX

# Flagship config (opt-in, task-specific geometry — see docs for trade-offs)
clf = LeadX(mode="pu", tune=False, n_bits=10, n_tables=80,
            score_type="lift", agg="log", feature_weighting="contrast",
            engine="rpforest", hier_depths="auto")
clf.fit(X_confirmed_positives, background=X_population)
scores = clf.score_samples(X_population)   # ranked review queue
```

## Build once, many tasks

```python
from leadx import LeadXBackbone

bb = LeadXBackbone(n_bits=16, n_tables=40).fit(X_population)  # hash once
task = bb.fit_task(mode="pu", seed_rows=confirmed_idx, background="cached",
                   score_type="lift", agg="log", hier_depths="auto")
ranking = task.score_cached()          # score the fitted population, no re-hash

codes = bb.transform(X_new_batch)      # hash a new batch once...
s1 = task.score_codes(codes)           # ...reuse the codes across many tasks
```

Measured at 10M rows x 100 features (24GB laptop): backbone 51s once,
task-head construction ~0.04s per task, full-population scoring ~31s per task.
Task-head cost is the reuse win; end-to-end totals depend on scoring volume —
see [`outputs/SCALE_VALIDATION_REPORT.md`](outputs/SCALE_VALIDATION_REPORT.md).

## Where LeadX fits

| Use case | What LeadX offers |
|---|---|
| Fraud investigation and rare-event discovery | Rank an unlabeled population using confirmed cases. |
| Repeated searches or target definitions over one feature space | A reusable backbone and inexpensive task-head construction. |
| Large-scale, memory-constrained review queues | Chunked scoring and top-k retrieval. |
| Existing supervised classifier | A candidate-generation stage before re-ranking. |
| High-cardinality categorical features | MinHash locality without a large one-hot feature matrix. |

## Benchmarks and evidence

- **Reuse and scale:** 10M-row backbone and streaming results above demonstrate the architecture's practical advantages.
- **Rare-event accuracy:** Against tuned XGBoost-PU, standard LeadX achieved +20% to +45% median PR-AUC on IEEE fraud (0.1–0.3%) and Home Credit (1%) across five draws per setting, but lost on Criteo 1:10,000 (−10.3%). Strong linear PU is also competitive.
- **Categorical features:** MinHash improved PR-AUC by 56% and Recall@0.5% by 37% versus one-hot on one IEEE fraud setting (5/5 paired draws).
- **Complementarity:** In exploratory work, the cascade and ensembles improved recall against untuned XGBoost in some ultra-rare regimes. These are useful starting points, not claims of superiority over tuned models.

LeadX is designed for retrieval under label scarcity and efficient reuse, not as a universal replacement for supervised learning. In a fully labeled moderate-imbalance setting, tuned boosting generally performs better. The strongest frozen-backbone result is speed rather than an accuracy advantage.

### Evidence and further reading

Earlier v0.2 headline XGBoost comparisons were revised after tuning the baseline in v0.5. The earlier +325% claim is superseded; learned partitions also remain experimental. The underlying reports and raw results are retained for comparison.

- [`COMBINER_REPORT.md`](outputs/COMBINER_REPORT.md) — how to spend one review
  budget across LeadX + XGBoost: a **cascade** (LeadX shortlists, XGBoost
  re-ranks) beats XGBoost alone by +22.5% Recall@0.1% (6/6 folds) at 1:1,000,
  and is the cheapest arrangement at scale. No meaningful gain at natural
  imbalance.
- [`COMPLEMENTARITY_REPORT.md`](outputs/COMPLEMENTARITY_REPORT.md) — LeadX vs
  XGBoost flag *different* transactions (overlap 0.11–0.12 at ultra imbalance);
  a rank-average ensemble adds +21% recall@0.1% over a PU-trained XGBoost
  (5/6 folds), but is neutral-to-harmful elsewhere.
- [`TEMPORAL_FRAUD_REPORT.md`](outputs/TEMPORAL_FRAUD_REPORT.md) — train on the
  past, score the future (IEEE fraud, rolling windows): LeadX survives temporal
  shift and drifts less than XGBoost (+27 pp at 1:1,000, 5/6), but is *not* more
  drift-robust than a linear PU baseline.
- [`CRITEO_PU_ULTRA_REPORT.md`](outputs/CRITEO_PU_ULTRA_REPORT.md) — 1:10,000 PU:
  **superseded** — its XGBoost baselines were untuned and collapsed; against tuned
  XGBoost-PU default LeadX loses on Criteo (see retraction above). Its
  linear-PU comparison (LeadX ties LogReg) still stands.
- [`learned_vs_tuned_xgb_raw.csv`](outputs/learned_vs_tuned_xgb_raw.csv) — v0.5:
  learned partitions and default LeadX vs XGBoost-PU tuned by seed
  cross-validation, 4 rare/ultra cells × 5 draws (DESIGN_NOTES §8i–8j).
- [`CATEGORICAL_MINHASH_REPORT.md`](outputs/CATEGORICAL_MINHASH_REPORT.md) —
  MinHash categorical handling beats one-hot +56% (5/5) on IEEE fraud.

- [`CRITEO_MULTISPLIT_GATE_REPORT.md`](outputs/CRITEO_MULTISPLIT_GATE_REPORT.md)
  — multi-split Criteo gate: 5 fresh group splits, 50 paired observations, and a
  Bagging-SVM baseline; PR accuracy parity, with an unconfirmed recall signal.
- [`CRITEO_SUPERVISED_IMBALANCE_REPORT.md`](outputs/CRITEO_SUPERVISED_IMBALANCE_REPORT.md)
  — isolates imbalance from label scarcity by giving every model full labels;
  LeadX loses at the natural 1:338 ratio.
- [`CRITEO_ULTRA_IMBALANCE_REPORT.md`](outputs/CRITEO_ULTRA_IMBALANCE_REPORT.md)
  — 10M-row, fully-labeled stress test at 1:1,000 and 1:10,000; no edge at
  1:1,000, preliminary PR/broad-shortlist crossover at 1:10,000.
- [`CRITEO_UPLIFT_REPORT.md`](outputs/CRITEO_UPLIFT_REPORT.md) — original
  fixed-split Criteo study and 13.98M-row scale replication; retained as the
  exploratory predecessor to the multi-split gate.
- [`IMBALANCE_FOCUS_REPORT.md`](outputs/IMBALANCE_FOCUS_REPORT.md) — rarity
  stress tests on Home Credit / IEEE Fraud vs PU-naive baselines and a
  full-label oracle.
- [`SCALE_VALIDATION_REPORT.md`](outputs/SCALE_VALIDATION_REPORT.md) — 1M-10M
  row timing/memory decomposition.
- [`DESIGN_NOTES.md`](DESIGN_NOTES.md) — every idea that was measured and
  **rejected** (9 so far), with numbers.

## Documentation

- [Thai documentation](README.th.md) – API, options, architecture and examples.
- [Design notes](DESIGN_NOTES.md) – research history, including measured and rejected approaches.
- [Benchmark index and raw artifacts](outputs/README.md) – detailed evidence, including baseline limitations.

## License & acknowledgments

MIT. See [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md).

Created by **Ponpiboon Satangput**.
