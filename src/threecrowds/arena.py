"""Arena pipeline: official leaderboard snapshots -> tidy panels.

Two outputs:

* ``family_panel``  : (snapshot date, family) -> best rating / best rank / n versions
                      — the *quality yardstick* (debut rank for Q1 tiers, ratings for Q2 bands).
* ``weekly_traffic``: week -> new battles on the whole platform
                      — the *enthusiast attention* signal. Per-model vote counts are NOT used
                        as attention because the platform decides which models get sampled.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import ARENA_PARQUET, week_start
from .registry import ModelRegistry, version_key

COLUMNS = ["model_name", "organization", "license", "rating", "rating_lower", "rating_upper",
           "vote_count", "rank", "category", "leaderboard_publish_date"]


def load_snapshots(path=ARENA_PARQUET, category: str = "overall") -> pd.DataFrame:
    """One row per (snapshot, model) for a single leaderboard category."""
    df = pd.read_parquet(path, columns=COLUMNS)
    df = df[df["category"] == category].drop(columns="category")
    df["date"] = pd.to_datetime(df.pop("leaderboard_publish_date"))
    df["version"] = df["model_name"].map(version_key)
    df["open_weight"] = df["license"].fillna("Proprietary").ne("Proprietary")
    return df.sort_values(["date", "rank"]).reset_index(drop=True)


def attach_families(df: pd.DataFrame, registry: ModelRegistry) -> pd.DataFrame:
    """Add brand/family columns; rows outside the registry get NaN."""
    pairs = df[["model_name", "organization"]].drop_duplicates()
    pairs["family"] = [registry.family_of_arena(m, o) for m, o in pairs.itertuples(index=False)]
    out = df.merge(pairs, on=["model_name", "organization"], how="left")
    out["brand"] = out["family"].map(lambda f: registry.brand_of(f) if isinstance(f, str) else np.nan)
    return out


def family_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Best version of each family in each snapshot."""
    fam = df.dropna(subset=["family"])
    return (fam.groupby(["date", "brand", "family"])
               .agg(rating=("rating", "max"), rank=("rank", "min"),
                    n_versions=("version", "nunique"), open_weight=("open_weight", "any"))
               .reset_index())


def debut(df: pd.DataFrame) -> pd.DataFrame:
    """Per family: first snapshot date and its best rank / rating at that snapshot."""
    panel = family_panel(df)
    first = panel.sort_values("date").groupby("family").head(1)
    return first.rename(columns={"date": "arena_first", "rank": "debut_rank",
                                 "rating": "debut_rating"})[
        ["brand", "family", "arena_first", "debut_rank", "debut_rating"]].reset_index(drop=True)


def weekly_traffic(df: pd.DataFrame) -> pd.DataFrame:
    """New battles per week across the platform.

    ``vote_count`` is cumulative per model. Summing it per snapshot does NOT work, because
    deprecated models leave the leaderboard and their votes vanish from the total. Instead:

    1. per model version, diff its cumulative ``vote_count`` between consecutive snapshots
       (negative diffs = LMArena re-filtering votes -> clipped to 0);
    2. each battle involves two models -> platform battles = sum of diffs / 2;
    3. snapshots are irregular (median 4 days apart): a diff covering several weeks is
       spread evenly over the days it covers, then summed per week.
    """
    d = df[df["vote_count"].fillna(0) > 0].sort_values(["version", "date"])  # 2023: no counts
    d = d.assign(prev_date=d.groupby("version")["date"].shift(),
                 new=d.groupby("version")["vote_count"].diff().clip(lower=0))
    d = d.dropna(subset=["prev_date"])
    d = d[d["new"] > 0]

    # spread each diff uniformly over the days (prev_date, date]
    days = (d["date"] - d["prev_date"]).dt.days.clip(lower=1)
    per_day = (d["new"] / days / 2).to_numpy()
    idx = np.repeat(np.arange(len(d)), days.to_numpy())
    offsets = np.concatenate([np.arange(1, n + 1) for n in days.to_numpy()])
    day = d["prev_date"].to_numpy()[idx] + offsets.astype("timedelta64[D]")
    daily = pd.Series(per_day[idx], index=pd.DatetimeIndex(day)).groupby(level=0).sum()

    weekly = daily.groupby(week_start(daily.index).values).sum().rename("new_battles")
    weekly.index.name = "week"
    weekly = weekly.asfreq("W-MON", fill_value=0).to_frame()
    weekly["n_snapshots"] = pd.Series(1, index=df["date"].drop_duplicates()) \
        .groupby(week_start(df["date"].drop_duplicates()).values).sum() \
        .reindex(weekly.index, fill_value=0)
    return weekly.reset_index()
