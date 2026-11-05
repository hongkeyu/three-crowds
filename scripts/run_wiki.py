"""Fetch Wikipedia pageviews for every title in the registry -> data/processed/wiki_*.parquet."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from threecrowds import wiki  # noqa: E402
from threecrowds.common import PROCESSED, REGISTRY_YAML  # noqa: E402
from threecrowds.registry import ModelRegistry  # noqa: E402

if __name__ == "__main__":
    reg = ModelRegistry.from_yaml(REGISTRY_YAML)
    daily = wiki.daily_views(reg)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(PROCESSED / "wiki_daily.parquet")
    wiki.weekly_brand_views(daily).to_parquet(PROCESSED / "wiki_weekly.parquet")
    print(f"{daily['title'].nunique()} titles, {daily['brand'].nunique()} brands, "
          f"{daily['date'].min().date()} -> {daily['date'].max().date()}")
