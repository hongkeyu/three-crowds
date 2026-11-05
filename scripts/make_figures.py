"""First-pass figures from data/processed -> figures/*.png"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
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
        g = c[c.layer == layer]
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
           title=f"Re-implementation check: Spearman ρ = {rho:.3f}  (n={len(m)})")
    fig.tight_layout()
    fig.savefig(FIGURES / "bt_validation.png")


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


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    fig_event_study()
    fig_bt_validation()
    fig_traffic()
    print("figures written to", FIGURES)
