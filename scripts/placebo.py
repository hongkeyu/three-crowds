"""Placebo test: is the post-release bump bigger than what a random week produces?

For each layer we compute the same statistic used in the event study (max ratio to
pre-release baseline within the response horizon) at every week of the series that is
NOT within +-4 weeks of any release, and compare the distribution with real releases.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from threecrowds.common import PROCESSED  # noqa: E402


def bump(series: pd.Series, t0, horizon: int, base: str) -> float:
    s = series
    pre = s[(s.index < t0) & (s.index >= t0 - pd.Timedelta(weeks=8 if base == "median8" else 4))]
    post = s[(s.index >= t0) & (s.index <= t0 + pd.Timedelta(weeks=horizon))]
    need = 8 if base == "median8" else 4
    if len(pre) < need or len(post) < horizon + 1:
        return np.nan
    b = pre.median() if base == "median8" else pre.mean()
    return post.max() / b if b > 0 else np.nan


if __name__ == "__main__":
    ev = pd.read_parquet(PROCESSED / "events.parquet")
    ev = ev[ev.exclude_reason.isna()]
    traffic = pd.read_parquet(PROCESSED / "arena_traffic.parquet").set_index("week")["new_battles"]
    wiki = pd.read_parquet(PROCESSED / "wiki_weekly.parquet").pivot(index="week", columns="brand", values="views")
    release_weeks = set(ev.t0_week)
    near = {w + pd.Timedelta(weeks=k) for w in release_weeks for k in range(-4, 5)}

    # enthusiasts: platform series
    real = np.array([bump(traffic, t, 4, "median8") for t in ev.t0_week])
    fake = np.array([bump(traffic, t, 4, "median8") for t in traffic.index if t not in near])
    real, fake = real[~np.isnan(real)], fake[~np.isnan(fake)]
    p = mannwhitneyu(real, fake, alternative="greater").pvalue
    print(f"enthusiasts: release median {np.median(real):.2f} (n={len(real)}) vs random-week median "
          f"{np.median(fake):.2f} (n={len(fake)}), Mann-Whitney p = {p:.3f}")

    # public: per brand, release weeks of that brand vs its other weeks
    real, fake = [], []
    for brand in wiki:
        s = wiki[brand]
        brand_weeks = set(ev.loc[ev.brand == brand, "t0_week"])
        real += [bump(s, t, 4, "mean4") for t in brand_weeks]
        fake += [bump(s, t, 4, "mean4") for t in s.index if t not in near]
    real, fake = np.array(real), np.array(fake)
    real, fake = real[np.isfinite(real)], fake[np.isfinite(fake)]
    p = mannwhitneyu(real, fake, alternative="greater").pvalue
    print(f"public:      release median {np.median(real):.2f} (n={len(real)}) vs random-week median "
          f"{np.median(fake):.2f} (n={len(fake)}), Mann-Whitney p = {p:.2g}")
