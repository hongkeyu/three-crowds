"""Validate our Bradley-Terry implementation on the 140k raw battles.

1. loop vs vectorized: same ratings, how much faster?
2. bootstrap CIs
3. Spearman correlation with the official leaderboard snapshot at the end of the battle window
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from threecrowds import arena, bt  # noqa: E402
from threecrowds.common import PROCESSED, RAW  # noqa: E402
from threecrowds.registry import version_key  # noqa: E402

if __name__ == "__main__":
    battles = pd.read_parquet(RAW / "arena" / "battles_140k.parquet")
    ts = pd.to_datetime(battles["timestamp"]).dt.tz_localize(None)
    print("winner:", battles["winner"].value_counts().to_dict(), "| window:", ts.min().date(), "->", ts.max().date())

    models, ia, ib, sa = bt.encode(battles)
    n = len(models)
    t = time.time(); r_vec = bt.fit_vectorized(ia, ib, sa, n); t_vec = time.time() - t
    t = time.time(); r_loop = bt.fit_loop(ia, ib, sa, n); t_loop = time.time() - t
    print(f"{n} models, {len(ia):,} battles | vectorized {t_vec:.2f}s, loop {t_loop:.2f}s "
          f"({t_loop / t_vec:.0f}x) | max |diff| = {np.abs(r_vec - r_loop).max():.1e}")

    t = time.time()
    ours = bt.leaderboard(battles, rounds=100)
    print(f"leaderboard + 100 bootstrap rounds: {time.time() - t:.1f}s, {len(ours)} models")
    ours.to_csv(PROCESSED / "bt_leaderboard_140k.csv", index=False)

    snaps = arena.load_snapshots()
    date = snaps.loc[snaps["date"] <= ts.max() + pd.Timedelta(days=7), "date"].max()
    official = snaps[snaps["date"] == date][["version", "rating", "rank"]]
    merged = ours.assign(version=ours["model"].map(version_key)).merge(
        official, on="version", suffixes=("_ours", "_official"))
    rho = spearmanr(merged["rating_ours"], merged["rating_official"]).statistic
    print(f"official snapshot {date.date()}: matched {len(merged)}/{len(ours)} models, Spearman rho = {rho:.3f}")
    merged.to_csv(PROCESSED / "bt_vs_official.csv", index=False)
    cols = ["model", "rating_ours", "ci_low", "ci_high", "rating_official", "rank_official"]
    print(merged.sort_values("rating_ours", ascending=False)[cols].head(10).round(0).to_string(index=False))
