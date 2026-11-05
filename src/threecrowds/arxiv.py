"""Research pipeline: arXiv metadata dump -> model mentions per paper.

The Kaggle dump is one JSON object per line, ~2.9M papers, 5.6 GB. We never load it
into memory: a generator yields batches of raw lines, a process pool parses + filters
+ scans each batch, and only papers that mention a model are kept.
"""
from __future__ import annotations

import json
from email.utils import parsedate_to_datetime
from itertools import islice
from multiprocessing import Pool
from typing import Iterator

import pandas as pd

from .common import ARXIV_JSONL, REGISTRY_YAML, START_DATE
from .registry import ModelRegistry

BATCH_SIZE = 5_000

_registry: ModelRegistry | None = None  # one copy per worker process


def _init_worker(registry_path: str) -> None:
    global _registry
    _registry = ModelRegistry.from_yaml(registry_path)


def read_batches(path=ARXIV_JSONL, batch_size: int = BATCH_SIZE) -> Iterator[list[str]]:
    """Yield lists of raw JSON lines; memory use is bounded by one batch."""
    with open(path, encoding="utf-8") as fh:
        while batch := list(islice(fh, batch_size)):
            yield batch


def submitted(paper: dict) -> pd.Timestamp:
    """Date of the first version (v1), e.g. 'Mon, 2 Apr 2007 19:18:42 GMT'."""
    return pd.Timestamp(parsedate_to_datetime(paper["versions"][0]["created"]).date())


def is_cs(categories: str) -> bool:
    return any(c.startswith("cs.") for c in categories.split())


def process_batch(lines: list[str], start: str = START_DATE) -> list[dict]:
    """Parse, filter (CS, submitted >= start) and scan one batch. Runs in a worker."""
    out, cutoff = [], pd.Timestamp(start)
    for line in lines:
        # cheap string test before paying for json.loads
        if '"cs.' not in line and ' cs.' not in line:
            continue
        paper = json.loads(line)
        if not is_cs(paper["categories"]):
            continue
        date = submitted(paper)
        if date < cutoff:
            continue
        text = f"{paper['title']} {paper['abstract']}".replace("\n", " ")
        m = _registry.find_mentions(text)
        out.append({
            "id": paper["id"],
            "date": date,
            "categories": paper["categories"],
            "families": sorted(m.families),
            "brands": sorted(m.brands),
            "text": text if m else None,     # keep text only for hits (for precision labelling)
        })
    return out


def scan(path=ARXIV_JSONL, processes: int = 4, registry_path=REGISTRY_YAML,
         log_every: int = 50) -> pd.DataFrame:
    """Scan the whole dump in parallel. Returns one row per CS paper since START_DATE."""
    rows: list[dict] = []
    with Pool(processes, initializer=_init_worker, initargs=(str(registry_path),)) as pool:
        for i, batch_rows in enumerate(pool.imap(process_batch, read_batches(path), chunksize=1)):
            rows.extend(batch_rows)
            if log_every and i % log_every == 0:
                print(f"batch {i:>4}: {len(rows):>8,} CS papers kept", flush=True)
    return pd.DataFrame(rows)


def weekly_mentions(papers: pd.DataFrame, level: str = "families",
                    categories: tuple[str, ...] | None = ("cs.CL", "cs.LG", "cs.AI")) -> pd.DataFrame:
    """week x (family|brand) -> number of papers mentioning it.

    ``categories`` restricts to papers listing at least one of them (None = all CS).
    Also returns ``n_papers`` per week so counts can be turned into shares.
    """
    from .common import week_start
    p = papers
    if categories:
        p = p[p["categories"].str.split().map(lambda cs: any(c in categories for c in cs))]
    p = p.assign(week=week_start(p["date"]).values)
    totals = p.groupby("week").size().rename("n_papers")
    hits = p[[level, "week"]].explode(level).dropna()
    counts = hits.groupby(["week", level]).size().rename("mentions").reset_index()
    return counts.merge(totals.reset_index(), on="week").rename(columns={"families": "family", "brands": "brand"})
