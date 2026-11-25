"""Q3 — single-crowd stars, at brand level (the public layer only exists per brand).

Each brand's share of the public layer (Wikipedia views) and of the research layer (arXiv
mentions). Arena contributes the quality axis (peak rating), not a third attention share:
per-model Arena votes are allocated by the platform (see arena.weekly_traffic).

``log_ratio`` = log10(research share / public share): > 0 research darling, < 0 public darling.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def brand_shares(wiki_weekly: pd.DataFrame, arxiv_brand: pd.DataFrame, panel: pd.DataFrame,
                 start=None, end=None) -> pd.DataFrame:
    w, a = wiki_weekly, arxiv_brand
    if start is not None:
        w, a = w[w["week"] >= start], a[a["week"] >= start]
    if end is not None:
        w, a = w[w["week"] < end], a[a["week"] < end]
    public = w.groupby("brand")["views"].sum()
    research = a.groupby("brand")["mentions"].sum()
    df = pd.concat([public.rename("views"), research.rename("mentions")], axis=1).fillna(0)
    df = df[(df["views"] > 0) & (df["mentions"] > 0)]       # brands present in both layers
    df["public_share"] = df["views"] / df["views"].sum()
    df["research_share"] = df["mentions"] / df["mentions"].sum()
    df["log_ratio"] = np.log10(df["research_share"] / df["public_share"])
    # OpenAI (ChatGPT) holds ~87% of all public views, which shifts every other ratio up.
    # The residual from a log-log fit is scale-free: how far a brand sits above/below the trend.
    x, y = np.log10(df["public_share"]), np.log10(df["research_share"])
    slope, intercept = np.polyfit(x, y, 1)
    df["residual"] = y - (intercept + slope * x)
    df["public_rank"] = df["public_share"].rank(ascending=False).astype(int)
    df["research_rank"] = df["research_share"].rank(ascending=False).astype(int)
    df["peak_rating"] = panel.groupby("brand")["rating"].max()
    df["open_share"] = panel.groupby("brand")["open_weight"].mean()
    return df.sort_values("residual", ascending=False)
