"""Public pipeline: Wikipedia pageviews -> weekly views per brand.

Redirect stitching: when an article is renamed (``Bard (chatbot)`` -> ``Gemini (chatbot)``),
the Pageviews API keeps the history under the title that was requested, so one brand's
attention is split across several titles. ``config/registry.yaml`` lists every title that
belongs to a brand; we fetch each and sum. :func:`discover_redirects` helps curate that list.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

from .common import START_DATE, disk_cache, rate_limited, week_start
from .registry import ModelRegistry

USER_AGENT = "three-crowds-dsga1007/0.1 (NYU course project; kh4300@nyu.edu)"
PAGEVIEWS = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
             "en.wikipedia/all-access/user/{title}/daily/{start}/{end}")
MEDIAWIKI = "https://en.wikipedia.org/w/api.php"


@rate_limited(0.2)
def _get_json(url: str, retries: int = 4) -> dict:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as err:
            if err.code == 404:          # no views recorded for this title (yet)
                return {"items": []}
            if err.code == 429 and attempt < retries - 1:
                # honour the server's Retry-After header, else exponential backoff
                retry_after = err.headers.get("Retry-After", "")
                time.sleep(int(retry_after) if retry_after.isdigit() else 2 ** (attempt + 1))
                continue
            raise
    raise RuntimeError(f"gave up on {url}")


@disk_cache("wiki_daily")
def fetch_daily(title: str, start: str = START_DATE, end: str = "2026-10-31") -> list[list]:
    """[[YYYY-MM-DD, views], ...] for one article title."""
    url = PAGEVIEWS.format(title=urllib.parse.quote(title.replace(" ", "_"), safe=""),
                           start=start.replace("-", ""), end=end.replace("-", ""))
    items = _get_json(url).get("items", [])
    return [[f"{i['timestamp'][:4]}-{i['timestamp'][4:6]}-{i['timestamp'][6:8]}", i["views"]]
            for i in items]


def discover_redirects(title: str) -> list[str]:
    """All titles redirecting to ``title`` (used once, to curate the registry by hand)."""
    params = {"action": "query", "format": "json", "redirects": 1, "prop": "redirects",
              "rdlimit": "max", "titles": title}
    page = next(iter(_get_json(f"{MEDIAWIKI}?{urllib.parse.urlencode(params)}")["query"]["pages"].values()))
    return [page["title"]] + [r["title"] for r in page.get("redirects", [])]


def daily_views(registry: ModelRegistry, **kw) -> pd.DataFrame:
    """Long table: date, brand, title, views."""
    rows = [
        (date, brand.name, title, views)
        for brand in registry.brands.values()
        for title in brand.wiki_titles
        for date, views in fetch_daily(title, **kw)
    ]
    df = pd.DataFrame(rows, columns=["date", "brand", "title", "views"])
    df["date"] = pd.to_datetime(df["date"])
    return df


def weekly_brand_views(daily: pd.DataFrame) -> pd.DataFrame:
    """week x brand -> total views (sum over stitched titles). Brands without any article
    are absent; weeks before an article existed are 0 (nobody could look it up)."""
    d = daily.assign(week=week_start(daily["date"]).values)
    wide = d.pivot_table(index="week", columns="brand", values="views", aggfunc="sum", fill_value=0)
    full = pd.date_range(wide.index.min(), wide.index.max(), freq="W-MON")
    wide = wide.reindex(full, fill_value=0)
    first, last = daily["date"].min(), daily["date"].max()
    wide = wide[(wide.index >= first) & (wide.index + pd.Timedelta(days=6) <= last)]  # full weeks only
    wide.index.name = "week"
    return wide.stack().rename("views").reset_index()
