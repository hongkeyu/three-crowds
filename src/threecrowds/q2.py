"""Q2 — open-weight premium. Descriptive only (n is small; no causal regression).

(a) Research, per family: mean arXiv attention (mentions per 1k CS papers) in the 26 weeks
    after release, open vs closed, within Arena debut-rank bands.
(b) Research vs quality over time: open-weight share of arXiv family mentions vs
    open-weight share of the Arena top-10, per month.
(c) Public, per brand: Wikipedia views are brand-level, so openness can only be compared
    across brands (brand = open if most of its families are open).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BANDS = [0, 5, 15, np.inf]
BAND_LABELS = ["top 5", "6-15", ">15"]
WINDOW = 26


def research_attention(events: pd.DataFrame, arxiv_family: pd.DataFrame, weeks: int = WINDOW) -> pd.DataFrame:
    a = arxiv_family.assign(per_1k=arxiv_family["mentions"] / arxiv_family["n_papers"] * 1000)
    last_week = a["week"].max()
    rows = []
    for ev in events.itertuples():
        end = ev.t0_week + pd.Timedelta(weeks=weeks)
        if end > last_week:
            continue                                          # window not fully observed yet
        w = a[(a["family"] == ev.family) & (a["week"] >= ev.t0_week) & (a["week"] < end)]
        rows.append({"family": ev.family, "brand": ev.brand, "open_weight": ev.open_weight,
                     "debut_rank": ev.debut_rank, "attention": w["per_1k"].sum() / weeks})
    df = pd.DataFrame(rows).dropna(subset=["debut_rank"])
    df["band"] = pd.cut(df["debut_rank"], BANDS, labels=BAND_LABELS)
    return df


def premium_table(att: pd.DataFrame) -> pd.DataFrame:
    t = att.groupby(["band", "open_weight"], observed=True)["attention"].agg(["median", "size"]).unstack()
    t.columns = [f"{stat}_{'open' if ow else 'closed'}" for stat, ow in t.columns]
    t["ratio_open_vs_closed"] = t["median_open"] / t["median_closed"]
    return t


def monthly_shares(papers: pd.DataFrame, panel: pd.DataFrame, open_by_family: pd.Series,
                   categories=("cs.CL", "cs.LG", "cs.AI")) -> pd.DataFrame:
    """Per month: share of family mentions going to open-weight families, and share of the
    Arena top-10 (best version per family) held by open-weight families."""
    p = papers[papers["categories"].str.split().map(lambda cs: any(c in categories for c in cs))]
    m = p[["date", "families"]].explode("families").dropna()
    m["open"] = m["families"].map(open_by_family)
    m["month"] = m["date"].dt.to_period("M")
    research = m.dropna(subset=["open"]).groupby("month")["open"].mean().rename("open_share_research")

    pn = panel.assign(month=panel["date"].dt.to_period("M"))
    last = pn.groupby("month")["date"].transform("max") == pn["date"]
    top = pn[last].sort_values("rank").groupby("month").head(10)
    arena = top.groupby("month")["open_weight"].mean().rename("open_share_arena_top10")
    return pd.concat([research, arena], axis=1).dropna()


def public_by_brand(wiki_weekly: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    share = events.groupby("brand")["open_weight"].mean()
    open_brand = pd.cut(share, [-0.01, 0.25, 0.75, 1.01], labels=["closed", "mixed", "open"]).rename("openness")
    v = wiki_weekly.groupby("brand")["views"].mean().rename("mean_weekly_views")
    return pd.concat([v, open_brand], axis=1).dropna().sort_values("mean_weekly_views", ascending=False)
