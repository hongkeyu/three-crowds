"""Run Q2 + Q3 and save their tables to data/processed."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from threecrowds import q2, q3  # noqa: E402
from threecrowds.common import PROCESSED as P  # noqa: E402

if __name__ == "__main__":
    ev_all = pd.read_parquet(P / "events.parquet")
    ev = ev_all[ev_all.exclude_reason.isna()]
    wiki = pd.read_parquet(P / "wiki_weekly.parquet")
    panel = pd.read_parquet(P / "arena_family_panel.parquet")

    att = q2.research_attention(ev, pd.read_parquet(P / "arxiv_weekly_family.parquet"))
    att.to_parquet(P / "q2_research_attention.parquet")
    table = q2.premium_table(att)
    print("Q2a research attention (mentions per 1k CS papers, mean over 26 weeks) by Arena debut band\n",
          table.round(2).to_string())
    shares = q2.monthly_shares(pd.read_parquet(P / "arxiv_papers.parquet"), panel,
                               ev_all.set_index("family")["open_weight"])
    shares.to_parquet(P / "q2_monthly_shares.parquet")
    first, last = shares.iloc[0], shares.iloc[-1]
    print(f"\nQ2b open-weight share of research mentions: {first.open_share_research:.0%} ({shares.index[0]}) -> "
          f"{last.open_share_research:.0%} ({shares.index[-1]}); Arena top-10 open share mean "
          f"{shares.open_share_arena_top10.mean():.0%}")
    pub = q2.public_by_brand(wiki, ev)
    pub.to_parquet(P / "q2_public_by_brand.parquet")
    print("\nQ2c public attention by brand\n", pub.round(0).to_string())

    s = q3.brand_shares(wiki, pd.read_parquet(P / "arxiv_weekly_brand.parquet"), panel)
    s.to_parquet(P / "q3_brand_shares.parquet")
    print("\nQ3 brand shares (residual > 0 = research darling)\n",
          s[["public_share", "research_share", "public_rank", "research_rank", "residual"]].round(3).to_string())
