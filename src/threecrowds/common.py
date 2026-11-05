"""Shared paths and small utilities (disk cache + rate limiting decorators)."""
from __future__ import annotations

import functools
import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config"
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
CACHE = ROOT / ".cache"
FIGURES = ROOT / "figures"

REGISTRY_YAML = CONFIG / "registry.yaml"
RELEASES_CSV = CONFIG / "release_dates.csv"
ARENA_PARQUET = RAW / "arena" / "leaderboard_text_full.parquet"
ARXIV_JSONL = RAW / "arxiv" / "arxiv-metadata-oai-snapshot.json"

START_DATE = "2023-01-01"


def disk_cache(namespace: str):
    """Memoise a JSON-serialisable function result on disk, keyed by its arguments.

    API calls are slow and rate-limited; re-running the pipeline should not re-download.
    """
    def decorator(fn):
        folder = CACHE / namespace

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            key = hashlib.sha1(json.dumps([args, kwargs], sort_keys=True, default=str).encode()).hexdigest()
            path = folder / f"{key}.json"
            if path.exists():
                return json.loads(path.read_text())
            result = fn(*args, **kwargs)
            folder.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result))
            return result

        return wrapper
    return decorator


def rate_limited(min_interval: float):
    """Ensure at least ``min_interval`` seconds between consecutive calls."""
    def decorator(fn):
        last = [0.0]

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            wait = last[0] + min_interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            try:
                return fn(*args, **kwargs)
            finally:
                last[0] = time.monotonic()

        return wrapper
    return decorator


def week_start(dates):
    """Map a Series of dates to the Monday of their ISO week (the panel's time index)."""
    import pandas as pd
    d = pd.to_datetime(pd.Series(dates))
    return (d - pd.to_timedelta(d.dt.weekday, unit="D")).dt.normalize()
