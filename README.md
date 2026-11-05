# Three Crowds, One Model

How attention to a new LLM propagates across the **public** (Wikipedia), **enthusiasts** (LMArena traffic)
and **researchers** (arXiv), 2023–2026. DS-GA 1007 Fall 2026 — Kevin Hong & Osborn Wang.

## Layout

```
config/registry.yaml        brand -> family -> Arena regex / Wikipedia titles / text regex  (hand-curated)
config/release_dates.csv    official release date per family (t = 0 of the event study)
src/threecrowds/
  registry.py   ModelRegistry: name normalisation, Arena->family mapping, mention extraction
  common.py     paths, @disk_cache, @rate_limited, week_start
  arena.py      leaderboard snapshots -> family panel, debut rank, weekly platform traffic
  bt.py         Bradley-Terry (MM algorithm) from scratch: pure-Python loop vs NumPy, bootstrap CIs
  wiki.py       Pageviews API client + redirect stitching -> weekly views per brand
  arxiv.py      streaming 5.6 GB JSONL with a generator + multiprocessing -> mentions per paper
  events.py     event-study windows, peak / half-peak timing, bootstrap medians
scripts/        one entry point per step (see below)
tests/          pytest for the registry (name mapping, true and false positives)
```

## Reproduce

Python 3.10 with pandas, pyarrow, numpy, scipy, matplotlib, pyyaml, pytest. Kaggle API token for arXiv.

```bash
# raw data (not in git)
#   data/raw/arena/leaderboard_text_full.parquet   HF lmarena-ai/leaderboard-dataset, config text, split full
#   data/raw/arxiv/arxiv-metadata-oai-snapshot.json  kaggle datasets download Cornell-University/arxiv
python scripts/download_battles.py     # 140k raw battles (keeps 7 columns, ~3 MB)
python scripts/run_wiki.py             # ~20 s, cached in .cache/
python scripts/run_arxiv.py 4          # ~4 min on 4 processes
python scripts/validate_bt.py          # our Bradley-Terry vs the official leaderboard
python scripts/build_panel.py          # events table + event study
python scripts/placebo.py              # release weeks vs random weeks
python scripts/make_figures.py
python -m pytest -q tests
```

## First results (Nov 4, preliminary)

| | |
|---|---|
| Bradley-Terry re-implementation | Spearman ρ = 0.974 vs official snapshot (41 models); NumPy 372x faster than the loop, identical to 1e-11 |
| arXiv | 548,525 CS papers since 2023; 31,926 mention a registry model |
| Public (Wikipedia) | peaks the week of release, median 1.8x baseline vs 1.2x in random weeks (p < 1e-5) |
| Enthusiasts (Arena traffic) | median 1.3x vs 1.1x random weeks, weak (p = 0.03, only 10 "quiet" weeks exist) |
| Research (arXiv) | half of peak attention after a median 12 weeks [10, 14]; top-10 Arena debuts get ~2x the peak |
