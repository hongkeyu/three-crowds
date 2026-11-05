"""Scan the full arXiv dump -> data/processed/arxiv_papers.parquet (+ weekly counts)."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from threecrowds import arxiv  # noqa: E402
from threecrowds.common import PROCESSED  # noqa: E402

if __name__ == "__main__":
    t0 = time.time()
    papers = arxiv.scan(processes=int(sys.argv[1]) if len(sys.argv) > 1 else 4)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    papers.to_parquet(PROCESSED / "arxiv_papers.parquet")
    arxiv.weekly_mentions(papers, "families").to_parquet(PROCESSED / "arxiv_weekly_family.parquet")
    arxiv.weekly_mentions(papers, "brands").to_parquet(PROCESSED / "arxiv_weekly_brand.parquet")
    hits = papers["brands"].str.len().gt(0).sum()
    print(f"done in {time.time() - t0:.0f}s: {len(papers):,} CS papers, {hits:,} mention a model")
