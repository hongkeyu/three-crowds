"""EDA promised in the proposal: coverage per family per layer, missing weeks,
spike detection, distribution of mentions per paper. Prints a report + saves figures/eda_*.png."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from threecrowds.common import FIGURES, PROCESSED as P  # noqa: E402


def spikes(s: pd.Series, window: int = 9, k: float = 5.0) -> pd.Series:
    """Weeks whose value exceeds the rolling median by k robust SDs (MAD-based)."""
    med = s.rolling(window, center=True, min_periods=3).median()
    mad = (s - med).abs().rolling(window, center=True, min_periods=3).median()
    return s[(s - med) > k * 1.4826 * mad.replace(0, np.nan)]


if __name__ == "__main__":
    wiki = pd.read_parquet(P / "wiki_weekly.parquet")
    traffic = pd.read_parquet(P / "arena_traffic.parquet")
    papers = pd.read_parquet(P / "arxiv_papers.parquet")
    fam_w = pd.read_parquet(P / "arxiv_weekly_family.parquet")
    panel = pd.read_parquet(P / "arena_family_panel.parquet")
    ev = pd.read_parquet(P / "events.parquet")

    print("== Coverage per layer")
    print(f"public     : {wiki.brand.nunique()} brands, weeks {wiki.week.min().date()} -> {wiki.week.max().date()}")
    print(f"enthusiasts: {len(traffic)} weeks {traffic.week.min().date()} -> {traffic.week.max().date()}, "
          f"{(traffic.n_snapshots == 0).sum()} weeks without a snapshot (filled by spreading diffs)")
    print(f"research   : {len(papers):,} CS papers, {fam_w.family.nunique()} families mentioned at least once")
    print(f"arena      : {panel.family.nunique()} families, {panel.date.nunique()} snapshots")

    cov = pd.DataFrame({
        "arena_snapshots": panel.groupby("family").date.nunique(),
        "arxiv_papers": fam_w.groupby("family").mentions.sum(),
    }).fillna(0).astype(int)
    cov["wiki_brand"] = cov.index.map(ev.set_index("family").brand).isin(wiki.brand.unique())
    print("\n== Families with thin coverage (<20 papers)")
    print(cov[cov.arxiv_papers < 20].sort_values("arxiv_papers").to_string())

    print("\n== Spikes in public attention (>5 robust SD above 9-week rolling median)")
    for b, g in wiki.groupby("brand"):
        sp = spikes(g.set_index("week").views)
        if len(sp):
            print(f"  {b:<10} " + ", ".join(f"{d.date()} ({v:,.0f})" for d, v in sp.head(5).items()))

    hits = papers[papers.brands.str.len() > 0]
    n_fam = hits.families.str.len()
    print(f"\n== Mentions per paper (papers with >= 1 model): mean {n_fam.mean():.2f} families, "
          f"{(n_fam == 0).mean():.0%} brand-only, {(n_fam >= 3).mean():.0%} mention 3+ families")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    n_fam.clip(upper=8).value_counts().sort_index().plot.bar(ax=axes[0], color="#00798c")
    axes[0].set(title="Families named per paper (8 = 8+)", xlabel="", ylabel="papers")
    share = papers.assign(m=papers.date.dt.to_period("M"), hit=papers.brands.str.len() > 0) \
        .groupby("m").hit.mean() * 100
    axes[1].plot(share.index.to_timestamp(), share.values, color="#00798c")
    axes[1].set(title="% of CS papers naming a registry model", ylabel="%")
    axes[1].xaxis.set_major_locator(mdates.YearLocator())
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    cov.arxiv_papers.sort_values().plot.barh(ax=axes[2], color="#00798c", logx=True, fontsize=5)
    axes[2].set(title="arXiv papers per family (log)")
    fig.tight_layout()
    fig.savefig(FIGURES / "eda_overview.png", dpi=150)
    print("\nsaved figures/eda_overview.png")
