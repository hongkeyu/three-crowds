"""Build notebooks/three_crowds.ipynb (the submission notebook) from code, then execute it.

Keeping the notebook generated from this file keeps it diff-able in git and guarantees the
notebook only *calls* the tested code in src/ instead of re-implementing it in cells.
"""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))      # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))        # noqa: E731

md("""
# Three Crowds, One Model
### How attention to a new LLM propagates across the public, enthusiasts and researchers (2023–2026)
DS-GA 1007, Fall 2026 — Kevin Hong (kh4300) & Osborn Wang (qw2167)

Every LLM leaves traces with three crowds that barely overlap:

| crowd | trace we measure | what it captures |
|---|---|---|
| **public** | Wikipedia pageviews of the model's brand | awareness |
| **enthusiasts** | weekly battles on LMArena (whole platform) | activity of the people who test models |
| **researchers** | model mentions in arXiv abstracts | research relevance |

LMArena ratings are used as a **quality yardstick**, not as attention: which models a voter sees is decided by
the platform, so per-model vote counts measure the sampling policy, not interest.

**Questions**
* **Q1 — propagation.** After a release, which crowd responds first, and how much later do the others follow?
  Do models that debut high on Arena draw faster or bigger responses?
* **Q2 — open-weight premium.** At similar quality, do open-weight models draw more research attention? Does the public care?
* **Q3 — single-crowd stars.** Which brands are much more popular with one crowd than with the other?

The heavy steps (5.6 GB arXiv scan, API downloads) are run by `scripts/` and cached in `data/processed/`;
this notebook loads those outputs and calls the functions in `src/threecrowds/`. See README for the full pipeline.
""")

code("""
import sys, time, timeit, inspect, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent / "src"))
sys.path.insert(0, str(Path.cwd().parent / "scripts"))

import numpy as np
import pandas as pd
from IPython.display import Image, display, Markdown

from threecrowds import arena, bt, events, q2, q3, wiki, arxiv
from threecrowds.common import PROCESSED as P, RAW, REGISTRY_YAML, FIGURES
from threecrowds.registry import ModelRegistry, normalize, version_key
import make_figures as figs

pd.set_option("display.width", 140, "display.max_columns", 20)
reg = ModelRegistry.from_yaml(REGISTRY_YAML)
print(f"{len(reg.brands)} brands, {len(reg.families)} families")
""")

md("""
## 1. Data

| layer | source | granularity | range |
|---|---|---|---|
| public | [Wikimedia Pageviews REST API](https://wikimedia.org/api/rest_v1/) (50 article titles) | daily views per title → weekly per brand | 2023-01 → 2026-10 |
| quality / enthusiasts | [`lmarena-ai/leaderboard-dataset`](https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset) (HF, CC-BY-4.0) | 253 official snapshots, 1.2M rows | 2023-05 → 2026-10 |
| quality (validation) | [`lmarena-ai/arena-human-preference-140k`](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k) | 135,634 raw battles | 2025-04 → 2025-07 |
| researchers | Kaggle [`Cornell-University/arxiv`](https://www.kaggle.com/datasets/Cornell-University/arxiv) (CC0) | 2.9M papers, 5.6 GB JSON lines | filtered to CS, 2023+ |
| release dates | hand-curated `config/release_dates.csv` | 62 families | official announcements |

**Granularity mismatch.** The public knows *brands* (ChatGPT), Arena ranks *versions* (`gpt-4o-2024-08-06`),
papers cite *families* (GPT-4o). Everything is mapped to one hierarchy, brand → family → version, by the `ModelRegistry`.
""")

md("""
## 2. ModelRegistry — one identity across three sources

`config/registry.yaml` holds, per family, a regex for Arena names and regexes for free text, plus the Wikipedia
titles of each brand. The class compiles it once and answers three questions: which family is this Arena model,
which titles belong to this brand, which models does this text mention.
""")
code("""
# Arena: display names and slugs of the same version collide after normalisation
for name, org in [("GPT-4o (2024-05-13)", "openai"), ("claude-3-5-sonnet-20240620", "anthropic"),
                  ("llama-3.1-nemotron-70b-instruct", "nvidia"), ("wizardlm-70b", "microsoft")]:
    print(f"{name:<34} -> family={reg.family_of_arena(name, org)!s:<11} key={version_key(name)}")
""")
code("""
# Free text: version-aware, and robust to the classic collisions
examples = [
    "We compare GPT-4 and GPT-4o, and fine-tune Llama-3-8B and Qwen2.5-7B.",
    "baselines: Claude AI (Sonnet 3.5), Gemini~2.5 Flash and DeepSeek's R1",
    "We prompt Claude to rate the answers.",                 # version-less -> brand only
    "a GLM with logit link",                                 # generalized linear model
    "a minimax optimization problem",                        # game theory
    "the llama and alpaca populations of the Andes",         # animals
    "information theory since Claude Shannon",               # person
]
for t in examples:
    m = reg.find_mentions(t)
    print(f"{t[:58]:<60} families={sorted(m.families)} brands={sorted(m.brands)}")
""")
code("""
import subprocess
print(subprocess.run([sys.executable, "-m", "pytest", "-q", "--color=no", "-p", "no:cacheprovider", "../tests"],
                     capture_output=True, text=True).stdout.strip().splitlines()[-1])
""")

md("""
## 3. Pipelines

### 3.1 Public — Wikipedia pageviews with redirect stitching
Articles get renamed (`Bard (chatbot)` → `Gemini (chatbot)`), and the API keeps each title's history separate.
A brand's attention is the sum over all its titles. The API client is wrapped in two decorators from
`common.py`: `@rate_limited` (minimum gap between calls) and `@disk_cache` (re-runs never re-download).
""")
code("""
print(inspect.getsource(wiki.fetch_daily))
daily = pd.read_parquet(P / "wiki_daily.parquet")
g = daily[daily.brand == "gemini"].groupby("title").views.sum().sort_values(ascending=False)
display(g.to_frame("views 2023–2026"))
print(f"Without stitching, Gemini would lose {g.drop('Gemini (chatbot)').sum() / g.sum():.0%} of its public attention.")
""")

md("""
### 3.2 Arena — snapshots → quality panel and platform traffic
`vote_count` is cumulative per model, and deprecated models drop out of the board, so summing it per snapshot
under-counts. We diff each version's count between consecutive snapshots, halve (two models per battle) and spread
each diff over the days it covers.
""")
code("""
overall = arena.attach_families(arena.load_snapshots(), reg)
print(f"{overall.date.nunique()} snapshots, {overall.version.nunique()} versions, "
      f"{overall.family.notna().mean():.0%} of rows mapped to a registry family")
traffic = pd.read_parquet(P / "arena_traffic.parquet")
display(traffic.sort_values("new_battles", ascending=False).head(5).round({"new_battles": 0}).astype({"new_battles": int}))
""")

md("""
### 3.3 Re-implementing the Arena rating: Bradley–Terry from scratch
$P(i \\text{ beats } j) = p_i/(p_i+p_j)$, fitted with the MM update $p_i \\leftarrow W_i / \\sum_j n_{ij}/(p_i+p_j)$
(ties = half a win). Same algorithm twice: a pure-Python loop over battles and a NumPy version on the count matrix.
""")
code("""
battles = pd.read_parquet(RAW / "arena" / "battles_140k.parquet")
models, ia, ib, sa = bt.encode(battles)
r_vec = bt.fit_vectorized(ia, ib, sa, len(models))  # warm-up
t_vec = min(timeit.repeat(lambda: bt.fit_vectorized(ia, ib, sa, len(models)), number=1, repeat=5))
t = time.perf_counter(); r_loop = bt.fit_loop(ia, ib, sa, len(models));      t_loop = time.perf_counter() - t
print(f"{len(ia):,} battles, {len(models)} models")
print(f"loop {t_loop:.2f}s | NumPy {t_vec:.3f}s | speed-up {t_loop / t_vec:.0f}x | max |difference| {np.abs(r_vec - r_loop).max():.1e}")
""")
code("""
figs.fig_bt_validation(); display(Image(FIGURES / "bt_validation.png", width=480))
""")

md("""
### 3.4 Researchers — streaming the 5.6 GB arXiv dump
The dump is never loaded into memory: a generator yields batches of 5,000 raw lines, a `multiprocessing.Pool`
parses, filters (CS, submitted ≥ 2023) and scans each batch; each worker holds its own compiled registry.
A cheap substring test skips `json.loads` for non-CS lines. Full scan: ~3.7 minutes on 4 processes.
""")
code("""
print(inspect.getsource(arxiv.read_batches))
papers = pd.read_parquet(P / "arxiv_papers.parquet")
print(f"{len(papers):,} CS papers since 2023; {(papers.brands.str.len() > 0).sum():,} mention a registry model")
""")

md("""
### 3.5 How good is the extractor?
Stratified sample of arXiv papers: 110 where the extractor found a model (→ precision) and 110 where it found none
but the abstract says "LLM"/"language model" (→ misses). Labels come from an LLM (Claude Fable 5.2, fixed prompt,
`scripts/llm_label.py`; raw answers in `labels/raw_llm/`). Round 1 errors were used to fix the regexes; round 2 is
a fresh sample.

| round | precision | recall (weighted by stratum size) |
|---|---|---|
| v1 regexes | 95.1% [91.8, 97.9] | 86.1% [78.8, 92.6] |
| v2 regexes, fresh sample | **97.9% [95.7, 99.5]** | **82.5% [72.6, 91.8]** |

Remaining misses: odd casing (`LLaMa`, `LLAMA`), API-style lowercase names (`claude-sonnet-4.5`) and bare "GPT".
""")
code("""
print(open("../labels/score_v2.log").read().split("per brand")[0])
""")

md("## 4. Exploratory analysis")
code("""
print(open("../data/processed/eda.log").read())
display(Image(FIGURES / "eda_overview.png", width=900))
""")
md("""
The spike list already tells a story: in the week of **2025-01-27** (DeepSeek-R1), public attention jumped not only
for DeepSeek (2.5M views) but simultaneously for Llama, Mistral, Qwen, OpenAI, Anthropic and Kimi — one release
pulled the public toward the whole field.
""")
code("""
figs.fig_timeline(); display(Image(FIGURES / "timeline_flagships.png", width=950))
""")

md("""
## 5. Q1 — Who responds first? (event study)
t = 0 is the week of each family's official release (57 releases after exclusions); window −4 … +52 weeks.
Public = brand views ÷ the brand's own pre-release mean; enthusiasts = platform battles ÷ the median of the 8 weeks
before; research = share of CS papers (per 1,000) naming the family, 4-week rolling mean.
Curves show every release with data; timing statistics use releases whose post-release window is complete
(public 12 weeks, enthusiasts 4, research 52), hence the smaller n in the table.
""")
code("""
ev = pd.read_parquet(P / "events.parquet")
display(ev[ev.exclude_reason.notna()][["family", "official_release", "arena_first", "exclude_reason"]])
print(open("../data/processed/build_panel.log").read().split("Q1")[1])
""")
code("""
figs.fig_event_study(); display(Image(FIGURES / "q1_event_study.png", width=950))
print(open("../data/processed/placebo.log").read())
""")
md("""
**Reading.** The public peaks within a week of release (median peak week 1; 1.8× baseline vs 1.2× in random weeks,
p < 10⁻⁵).
Researchers take about **12 weeks to reach half of their peak** [10, 15] — writing papers takes months.
Top-10 Arena debuts draw roughly **twice the research peak** of other releases. The enthusiast signal is weak
(p = 0.03): since 2024 a model ships almost every week, so only 10 "quiet" weeks exist as a control, and platform
traffic cannot be attributed to a single release.
""")

md("## 6. Q2 — Is there an open-weight premium?")
code("""
print(open("../data/processed/q2_q3.log").read().split("Q3")[0])
figs.fig_q2_shares(); display(Image(FIGURES / "q2_open_share.png", width=700))
figs.fig_q2_bands();  display(Image(FIGURES / "q2_bands.png", width=560))
""")
md("""
**Reading.** Researchers moved to open weights: the open share of arXiv model mentions rose from 29% (Jan 2024)
to 68% (Oct 2026), while open models held 20–50% of the Arena top-10 with no trend. By debut band, open models draw
2.9× the research attention of closed ones in the top 5 (4 open vs 17 closed) and 0.5× in ranks 6–15. Publicly, DeepSeek is the only
open-weight brand with mass attention; the rest of the public layer is dominated by closed brands.
""")

md("## 7. Q3 — Single-crowd stars")
code("""
s = pd.read_parquet(P / "q3_brand_shares.parquet")
display(s[["public_share", "research_share", "public_rank", "research_rank", "residual"]].round(3))
figs.fig_q3(); display(Image(FIGURES / "q3_brands.png", width=600))
""")
md("""
**Reading.** Residuals from the log-log trend (ChatGPT alone holds 87% of public views, so raw ratios are useless):
**Qwen, Llama and Gemma are research darlings** — all open-weight. **Grok, MiniMax, Cohere and Kimi lean public.**
DeepSeek and OpenAI sit on the line: big in both. Our proposal hypothesis "Gemini = public-high / research-low"
is **not supported**; Gemini sits slightly on the research side.
""")

md("""
## 8. Limitations
* **Enthusiasts are measured at platform level only.** Per-model Arena votes are allocated by the platform.
* **Extractor recall ≈ 83%**; misses are mostly unusual spellings.
* **Brand-level public layer.** Wikipedia cannot separate GPT-4o from GPT-5, nor open from closed within a brand.
* **Release dates** for 2026 models come from web sources with medium confidence (`config/release_dates.csv`).
* **Overlapping releases.** Big launches cluster; event windows of different families overlap.

## 9. Conclusions
1. Attention reaches the public in **days**, researchers in **months** (≈ 12 weeks to half-peak).
2. Quality matters for research: top-10 Arena debuts get about **2× the research peak**.
3. Research attention **decoupled from the quality frontier** toward open weights (68% of mentions vs ~40% of the top-10).
4. The research favourites (Qwen, Llama, Gemma) are almost invisible to the public; the public's top brands besides DeepSeek are closed (OpenAI, Gemini, Anthropic, Grok).
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                               "language": "python"}})
out = ROOT / "notebooks" / "three_crowds.ipynb"
out.parent.mkdir(exist_ok=True)
NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(out.parent)}}).execute()
nbf.write(nb, out)
print("wrote", out)
