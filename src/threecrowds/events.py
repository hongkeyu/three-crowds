"""Q1 event study: how each crowd responds around a model family's release.

For every release (t = 0, week of the official announcement) we cut a window of weeks
[-PRE, +POST] out of three weekly series:

* public      — Wikipedia views of the family's *brand* (the public doesn't know versions),
                as a ratio to the brand's own pre-release baseline (weeks -4..-1)
* enthusiasts — platform-wide new Arena battles, as a ratio to the median of the 8 weeks
                before t = 0 (detrends Arena's overall growth)
* research    — share of CS papers (per 1,000) that mention the *family*

From each curve we read: peak week, peak size, and weeks until half the peak is reached.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PRE, POST = 4, 52
BASELINE = range(-4, 0)


def _window(series: pd.Series, t0: pd.Timestamp) -> pd.Series:
    """Values at weeks t0-PRE .. t0+POST, indexed by relative week; missing weeks -> NaN."""
    rel = pd.Index(range(-PRE, POST + 1), name="rel_week")
    weeks = t0 + pd.to_timedelta(np.asarray(rel) * 7, unit="D")
    return pd.Series(series.reindex(weeks).to_numpy(), index=rel)


def event_curves(events: pd.DataFrame, wiki_weekly: pd.DataFrame,
                 traffic: pd.DataFrame, arxiv_family: pd.DataFrame) -> pd.DataFrame:
    """Long table: family, layer, rel_week, value (normalised as described above)."""
    wiki = wiki_weekly.pivot(index="week", columns="brand", values="views")
    battles = traffic.set_index("week")["new_battles"]
    arx = arxiv_family.assign(per_1k=arxiv_family["mentions"] / arxiv_family["n_papers"] * 1000) \
        .pivot(index="week", columns="family", values="per_1k")
    arx = arx.reindex(pd.date_range(arx.index.min(), arx.index.max(), freq="W-MON")).fillna(0)
    arx = arx.rolling(4, min_periods=1).mean()   # paper counts are noisy week to week

    out = []
    for ev in events.itertuples():
        t0 = ev.t0_week
        if ev.brand in wiki:
            w = _window(wiki[ev.brand], t0)
            base = w.loc[list(BASELINE)].mean()
            out.append(("public", ev.family, w / base if base > 0 else w * np.nan))
        b = _window(battles, t0)
        pre = battles[(battles.index < t0) & (battles.index >= t0 - pd.Timedelta(weeks=8))]
        if len(pre) == 8:
            out.append(("enthusiasts", ev.family, b / pre.median()))
        if ev.family in arx:
            out.append(("research", ev.family, _window(arx[ev.family], t0)))
    return pd.concat(
        [s.rename("value").reset_index().assign(layer=layer, family=fam) for layer, fam, s in out],
        ignore_index=True)


def summarize(curves: pd.DataFrame, horizon: dict[str, int] | None = None) -> pd.DataFrame:
    """Per (family, layer): peak week, peak value, weeks to reach half of the peak.

    ``horizon`` caps how far after t=0 we look per layer; events whose window is not fully
    observed (too recent) are flagged ``censored``.
    """
    horizon = horizon or {"public": 12, "enthusiasts": 4, "research": 52}
    rows = []
    for (fam, layer), g in curves.groupby(["family", "layer"]):
        post = g[(g["rel_week"] >= 0) & (g["rel_week"] <= horizon[layer])].set_index("rel_week")["value"]
        if post.dropna().empty:
            continue
        peak_week = int(post.idxmax())
        peak = float(post.max())
        half = post[post >= peak / 2].index.min() if layer == "research" else np.nan
        rows.append({"family": fam, "layer": layer, "peak_week": peak_week, "peak": peak,
                     "weeks_to_half_peak": half, "censored": post.isna().any()})
    return pd.DataFrame(rows)


def bootstrap_median(x: np.ndarray, rounds: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Median and 95% percentile-bootstrap CI (resampling events)."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(x, size=(rounds, len(x)), replace=True), axis=1)
    return float(np.median(x)), *map(float, np.percentile(meds, [2.5, 97.5]))
