"""First-pass figures from data/processed -> figures/*.png"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from threecrowds.common import FIGURES, PROCESSED  # noqa: E402

COLORS = {"public": "#d1495b", "enthusiasts": "#edae49", "research": "#00798c"}
LABELS = {"public": "Public — Wikipedia views (brand)",
          "enthusiasts": "Enthusiasts — Arena battles (platform)",
          "research": "Research — arXiv mentions (family)"}
plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False})


def fig_event_study():
    """Three panels, each in its natural unit (layers aren't comparable in level, only in timing)."""
    c = pd.read_parquet(PROCESSED / "event_curves.parquet")
    units = {"public": "views / pre-release baseline", "enthusiasts": "battles / pre-release median",
             "research": "papers mentioning family per 1k CS papers"}
    xmax = {"public": 16, "enthusiasts": 16, "research": 52}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, layer in zip(axes, ["public", "enthusiasts", "research"]):
        g = c[c.layer == layer].dropna(subset=["value"])
        q = g.groupby("rel_week")["value"].quantile([.25, .5, .75]).unstack()
        ax.plot(q.index, q[0.5], color=COLORS[layer], lw=2)
        ax.fill_between(q.index, q[0.25], q[0.75], color=COLORS[layer], alpha=.18)
        ax.axvline(0, color="grey", lw=.8, ls="--")
        if layer != "research":
            ax.axhline(1, color="grey", lw=.6)
        ax.set(title=f"{LABELS[layer]}\n(n={g.family.nunique()} releases)", xlabel="weeks since release",
               ylabel=units[layer], xlim=(-4, xmax[layer]))
        ax.title.set_fontsize(9)
    fig.suptitle("Median response to a model release (IQR shaded)", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES / "q1_event_study.png", bbox_inches="tight")


def fig_bt_validation():
    m = pd.read_csv(PROCESSED / "bt_vs_official.csv")
    rho = spearmanr(m.rating_ours, m.rating_official).statistic
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.errorbar(m.rating_official, m.rating_ours, yerr=[m.rating_ours - m.ci_low, m.ci_high - m.rating_ours],
                fmt="o", ms=3, color="#30638e", ecolor="#30638e55", lw=1)
    ax.set(xlabel="official LMArena rating (snapshot 2025-07-28)", ylabel="our Bradley-Terry rating (95% CI)",
           title=f"Spearman ρ = {rho:.3f}  (n = {len(m)} models)")
    fig.tight_layout()
    fig.savefig(FIGURES / "bt_validation.png", bbox_inches="tight")


def fig_traffic():
    t = pd.read_parquet(PROCESSED / "arena_traffic.parquet")
    ev = pd.read_parquet(PROCESSED / "events.parquet")
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(t.week, t.new_battles / 1e3, color=COLORS["enthusiasts"], lw=1.4)
    big = ev[ev.exclude_reason.isna() & (ev.debut_rank <= 3)]
    for r in big.itertuples():
        ax.axvline(r.t0_week, color="grey", lw=.5, alpha=.6)
        ax.text(r.t0_week, ax.get_ylim()[1] * .97, r.family, rotation=90, fontsize=6, va="top", ha="right")
    ax.set(ylabel="new battles / week (k)", title="Arena platform traffic; grey lines = releases that debuted top-3")
    fig.tight_layout()
    fig.savefig(FIGURES / "arena_traffic.png")


def fig_q2_shares():
    s = pd.read_parquet(PROCESSED / "q2_monthly_shares.parquet")
    s = s[s.index >= pd.Period("2024-01", "M")]          # 2023: too few families on the board
    x = s.index.to_timestamp()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(x, s.open_share_research * 100, color=COLORS["research"], lw=2, label="share of arXiv model mentions")
    ax.plot(x, s.open_share_arena_top10 * 100, color="#555", lw=1.5, ls="--", label="share of Arena top-10 families")
    ax.set(ylabel="% open-weight", ylim=(0, 100),
           title="Researchers moved to open-weight models; the quality frontier did not")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES / "q2_open_share.png")


def fig_q2_bands():
    att = pd.read_parquet(PROCESSED / "q2_research_attention.parquet")
    fig, ax = plt.subplots(figsize=(6, 3.8))
    bands = ["top 5", "6-15", ">15"]
    for k, (ow, color) in enumerate([(False, "#30638e"), (True, "#00798c")]):
        for b_i, band in enumerate(bands):
            v = att[(att.band == band) & (att.open_weight == ow)]
            xs = np.full(len(v), b_i + (k - .5) * .35) + np.random.default_rng(b_i).uniform(-.06, .06, len(v))
            ax.scatter(xs, v.attention, s=22, color=color, alpha=.8, label=("open" if ow else "closed") if b_i == 0 else None)
            if len(v):
                ax.hlines(v.attention.median(), b_i + (k - .5) * .35 - .12, b_i + (k - .5) * .35 + .12, color=color, lw=2)
    ax.set_xticks(range(3), bands)
    ax.set(xlabel="Arena debut rank", ylabel="arXiv mentions per 1k CS papers\n(mean over 26 weeks after release)",
           title="Research attention by debut rank (bars = median)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "q2_bands.png")


def fig_q3():
    s = pd.read_parquet(PROCESSED / "q3_brand_shares.parquet")
    fig, ax = plt.subplots(figsize=(6.4, 5))
    color = np.where(s.open_share > .75, "#00798c", np.where(s.open_share < .25, "#30638e", "#999"))
    ax.scatter(s.public_share * 100, s.research_share * 100, s=40 + (s.peak_rating - 1300).clip(0) * .8,
               c=color, alpha=.85, edgecolor="white")
    nudge = {"anthropic": (-52, 4), "gemini": (4, 7), "deepseek": (4, -10), "llama": (4, 5)}
    for b, r in s.iterrows():
        ax.annotate(b, (r.public_share * 100, r.research_share * 100), fontsize=8,
                    xytext=nudge.get(b, (4, 3)), textcoords="offset points")
    x = np.logspace(np.log10(s.public_share.min() * 100), np.log10(s.public_share.max() * 100))
    slope, inter = np.polyfit(np.log10(s.public_share * 100), np.log10(s.research_share * 100), 1)
    ax.plot(x, 10 ** inter * x ** slope, color="grey", lw=.8, ls="--")
    ax.set(xscale="log", yscale="log", xlabel="share of public attention (Wikipedia views, %)",
           ylabel="share of research attention (arXiv mentions, %)",
           title="Above the line: research darlings. Below: public darlings\n"
                 "(teal = open-weight, blue = closed, size = peak Arena rating)")
    ax.title.set_fontsize(9)
    fig.tight_layout()
    fig.savefig(FIGURES / "q3_brands.png")


def fig_timeline():
    """Three layers, small multiples for flagship brands (z-scored within brand and layer)."""
    wiki = pd.read_parquet(PROCESSED / "wiki_weekly.parquet")
    arx = pd.read_parquet(PROCESSED / "arxiv_weekly_brand.parquet")
    arx = arx.assign(v=arx.mentions / arx.n_papers * 1000)
    ev = pd.read_parquet(PROCESSED / "events.parquet")
    brands = ["openai", "anthropic", "gemini", "llama", "deepseek", "qwen"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.5), sharex=True)
    for ax, b in zip(axes.flat, brands):
        for series, layer in [(wiki[wiki.brand == b].set_index("week").views, "public"),
                              (arx[arx.brand == b].set_index("week").v, "research")]:
            s = series.rolling(4, min_periods=1).mean()
            ax.plot(s.index, (s - s.mean()) / s.std(), color=COLORS[layer], lw=1.3, label=layer)
        for r in ev[(ev.brand == b) & ev.exclude_reason.isna()].itertuples():
            ax.axvline(r.t0_week, color="grey", lw=.5, alpha=.6)
            ax.text(r.t0_week, ax.get_ylim()[1], r.family, rotation=90, fontsize=6, va="top", ha="right", color="grey")
        ax.set_title(b, fontsize=10)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.tick_params(axis="x", labelsize=8)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.supylabel("z-score (4-week rolling)")
    fig.suptitle("Public (Wikipedia) vs research (arXiv) attention; grey = family releases", y=1.0)
    fig.tight_layout()
    fig.savefig(FIGURES / "timeline_flagships.png", bbox_inches="tight")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    fig_event_study()
    fig_bt_validation()
    fig_traffic()
    fig_q2_shares()
    fig_q2_bands()
    fig_q3()
    fig_timeline()
    print("figures written to", FIGURES)
