"""Build all processed tables and run the Q1 event study.

Inputs : config/registry.yaml, config/release_dates.csv, data/raw/arena/*.parquet,
         data/processed/wiki_*.parquet (scripts/run_wiki.py), arxiv_*.parquet (scripts/run_arxiv.py)
Outputs: data/processed/{arena_family_panel, arena_traffic, events, event_curves, event_summary}.parquet
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from threecrowds import arena, events  # noqa: E402
from threecrowds.common import PROCESSED, REGISTRY_YAML, RELEASES_CSV, week_start  # noqa: E402
from threecrowds.registry import ModelRegistry  # noqa: E402

MAX_ARENA_LAG_DAYS = 180   # official release vs first Arena snapshot; larger = family definition mismatch

if __name__ == "__main__":
    reg = ModelRegistry.from_yaml(REGISTRY_YAML)

    # ---------------------------------------------------------------- arena
    overall = arena.attach_families(arena.load_snapshots(category="overall"), reg)
    coding = arena.attach_families(arena.load_snapshots(category="coding"), reg)
    arena.family_panel(overall).to_parquet(PROCESSED / "arena_family_panel.parquet")
    traffic = arena.weekly_traffic(overall)
    traffic.to_parquet(PROCESSED / "arena_traffic.parquet")

    # ---------------------------------------------------------------- events table
    rel = pd.read_csv(RELEASES_CSV, parse_dates=["official_release"])[
        ["brand", "family", "official_release", "confidence"]]
    deb = arena.debut(overall).drop(columns="brand")
    deb_code = arena.debut(coding)[["family", "debut_rank"]].rename(columns={"debut_rank": "debut_rank_coding"})
    first_open = (overall.dropna(subset=["family"]).sort_values("date")
                  .groupby("family").head(1)[["family", "open_weight"]])
    ev = rel.merge(deb, on="family", how="left").merge(deb_code, on="family", how="left") \
            .merge(first_open, on="family", how="left")
    # Arena snapshots start 2023-05-08: for earlier releases the "debut" is just the first snapshot
    before_arena = ev["official_release"] < overall["date"].min()
    ev.loc[before_arena, ["arena_first", "debut_rank", "debut_rating", "debut_rank_coding"]] = None
    ev["arena_lag_days"] = (ev["arena_first"] - ev["official_release"]).dt.days
    ev["t0_week"] = week_start(ev["official_release"]).values
    ev["exclude_reason"] = None
    ev.loc[ev["arena_lag_days"].abs() > MAX_ARENA_LAG_DAYS, "exclude_reason"] = "family definition mismatch (arena lag)"
    ev.loc[ev["official_release"] < "2023-02-01", "exclude_reason"] = "released before data window"
    ev["top10_debut"] = ev["debut_rank"] <= 10
    ev.to_parquet(PROCESSED / "events.parquet")
    use = ev[ev["exclude_reason"].isna()]
    print(f"events: {len(ev)} families, {len(use)} used; excluded:")
    print(ev.loc[ev["exclude_reason"].notna(), ["family", "exclude_reason"]].to_string(index=False))

    # ---------------------------------------------------------------- event study
    curves = events.event_curves(
        use,
        pd.read_parquet(PROCESSED / "wiki_weekly.parquet"),
        traffic,
        pd.read_parquet(PROCESSED / "arxiv_weekly_family.parquet"),
    )
    curves = curves.merge(use[["family", "top10_debut", "open_weight"]], on="family")
    curves.to_parquet(PROCESSED / "event_curves.parquet")
    summ = events.summarize(curves).merge(use[["family", "brand", "debut_rank", "top10_debut", "open_weight"]],
                                          on="family")
    summ.to_parquet(PROCESSED / "event_summary.parquet")

    print("\nQ1 — time to peak (weeks after release), median [95% bootstrap CI] across families")
    for layer, col in [("public", "peak_week"), ("enthusiasts", "peak_week"), ("research", "weeks_to_half_peak")]:
        s = summ[(summ["layer"] == layer) & ~summ["censored"]]
        for tier, g in [("all", s), ("top-10 debut", s[s["top10_debut"] == True]),  # noqa: E712
                        ("other", s[s["top10_debut"] == False])]:  # noqa: E712
            if len(g) >= 3:
                med, lo, hi = events.bootstrap_median(g[col].to_numpy())
                print(f"  {layer:<11} {col:<19} {tier:<13} n={len(g):>2}  {med:5.1f} [{lo:.1f}, {hi:.1f}]"
                      f"   peak size median {g['peak'].median():.2f}")
