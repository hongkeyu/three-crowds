"""Draw the manual-labelling sample for measuring extractor precision and recall.

Strata (cs.CL / cs.LG / cs.AI papers since 2023):
  hit     — the extractor found >= 1 model           -> precision (are the detections right?)
  nohit   — no model found, but the abstract says "LLM" / "language model"
            (where misses are plausible)               -> recall (what did we miss?)

200 unique papers (100 hit + 100 nohit), split evenly between two annotators, plus 20
shared papers that both label (for Cohen's kappa). Output: one xlsx per annotator.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from threecrowds.arxiv import is_cs, read_batches, submitted  # noqa: E402
from threecrowds.common import PROCESSED, REGISTRY_YAML, ROOT  # noqa: E402
from threecrowds.registry import ModelRegistry  # noqa: E402

ANNOTATORS = ["kevin", "osborn"]
N_PER_STRATUM, N_SHARED = 100, 20
SEED = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 1007
CORE = {"cs.CL", "cs.LG", "cs.AI"}
LLM_TERMS = re.compile(r"\bLLMs?\b|language models?", re.IGNORECASE)
OUT = ROOT / "labels"


def core_mask(cats: pd.Series) -> pd.Series:
    return cats.str.split().map(lambda cs: bool(CORE.intersection(cs)))


def fetch_texts(ids: set[str]) -> dict[str, str]:
    """Second pass over the dump for the no-hit papers (their text wasn't stored)."""
    found = {}
    for batch in read_batches():
        for line in batch:
            m = re.match(r'\{"id":"([^"]+)"', line)
            if m and m.group(1) in ids:
                p = json.loads(line)
                found[p["id"]] = f"{p['title']} {p['abstract']}".replace("\n", " ")
        if len(found) == len(ids):
            break
    return found


def candidate_nohit(papers: pd.DataFrame, rng, k: int) -> pd.DataFrame:
    """No-hit core papers whose abstract mentions LLMs. We don't have their text yet, so
    oversample ids, fetch text, then keep the first k that pass the LLM-term filter."""
    pool = papers[(papers["brands"].str.len() == 0)].sample(frac=1, random_state=SEED)
    out, seen = [], 0
    for start in range(0, len(pool), 3000):
        chunk = pool.iloc[start:start + 3000]
        texts = fetch_texts(set(chunk["id"]))
        chunk = chunk.assign(text=chunk["id"].map(texts)).dropna(subset=["text"])
        seen += len(chunk)
        out.append(chunk[chunk["text"].str.contains(LLM_TERMS)])
        if sum(map(len, out)) >= k:
            break
    found = pd.concat(out)
    # population size of this stratum, estimated from the share of LLM-term papers we saw
    candidate_nohit.population = round(len(pool) * len(found) / seen)
    return found.head(k)


def highlight(reg: ModelRegistry, text: str) -> tuple[str, list[str]]:
    spans = reg.find_spans(text)
    pieces, last = [], 0
    for s, e, label in spans:
        pieces += [text[last:s], f"【{text[s:e]} → {label}】"]
        last = e
    pieces.append(text[last:])
    return "".join(pieces), sorted({lab for *_, lab in spans})


def write_sheet(df: pd.DataFrame, reg: ModelRegistry, path: Path, prefill: dict | None = None) -> None:
    """prefill: sample_id -> (wrong, missed, notes), e.g. answers from the LLM annotator."""
    prefill = prefill or {}
    wb = Workbook()
    ws = wb.active
    ws.title = "label"
    head = ["sample_id", "arxiv_url", "text (detections marked 【…】)", "detected",
            "WRONG (detected labels that are wrong)", "MISSED (models mentioned but not detected)", "notes"]
    ws.append(head)
    for r in df.itertuples():
        wrong, missed, notes = prefill.get(r.sample_id, ("", "", ""))
        ws.append([r.sample_id, f"https://arxiv.org/abs/{r.id}", r.marked, ", ".join(r.detected), wrong, missed, notes])
    widths = [10, 30, 110, 22, 28, 28, 20]
    for col, w in zip("ABCDEFG", widths):
        ws.column_dimensions[col].width = w
    for cell in ws[1]:
        cell.font = Font(bold=True)
    yellow = PatternFill("solid", fgColor="FFF2CC")
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        row[4].fill = row[5].fill = yellow
    ws.freeze_panes = "C2"

    ref = wb.create_sheet("families")
    ref.append(["brand", "family", "label to write", "example names"])
    examples = {"o-series": "o1, o1-preview, o3-mini, o4-mini", "llama-3.x": "Llama 3.1/3.2/3.3",
                "qwen3.5+": "Qwen3.5 … Qwen3.8", "deepseek-v1v2": "DeepSeek LLM 67B, DeepSeek-V2, Coder-V2"}
    for b in reg.brands.values():
        ref.append([b.name, "(version-less)", b.name, f"e.g. just '{b.name}' without a version"])
        for f in b.families:
            ref.append([b.name, f, f, examples.get(f, "")])
    for col, w in zip("ABCD", [12, 16, 16, 50]):
        ref.column_dimensions[col].width = w

    guide = wb.create_sheet("README")
    for line in [
        "For every row, read the text. Detections are marked 【matched text → label】.",
        "WRONG: list labels in 'detected' that are wrong (not an LLM, or wrong family). Comma-separated. Empty = all correct.",
        "MISSED: list labels (from sheet 'families') of models that ARE mentioned but not detected. Empty = nothing missed.",
        "Version-less mention (e.g. 'Claude', 'ChatGPT') -> use the brand label (e.g. anthropic, openai).",
        "Count only the 16 brands in the 'families' sheet. Other models (Vicuna, BERT, T5...) are out of scope: ignore them.",
        "A model counts as mentioned even if only used as a baseline or named in passing.",
        "If unsure, write your doubt in 'notes' and leave the label columns as your best guess.",
    ]:
        guide.append([line])
    guide.column_dimensions["A"].width = 130
    wb.move_sheet("README", offset=-2)
    wb.save(path)


if __name__ == "__main__":
    reg = ModelRegistry.from_yaml(REGISTRY_YAML)
    rng = np.random.default_rng(SEED)
    papers = pd.read_parquet(PROCESSED / "arxiv_papers.parquet")
    papers = papers[core_mask(papers["categories"])]

    n_total = N_PER_STRATUM + N_SHARED // 2
    hits = papers[papers["brands"].str.len() > 0].sample(n_total, random_state=SEED).assign(stratum="hit")
    nohits = candidate_nohit(papers, rng, n_total).assign(stratum="nohit")
    sample = pd.concat([hits, nohits]).sample(frac=1, random_state=SEED).reset_index(drop=True)
    sample["sample_id"] = [f"S{i:03d}" for i in range(len(sample))]
    marked = sample["text"].map(lambda t: highlight(reg, t))
    sample["marked"] = marked.str[0]
    sample["detected"] = marked.str[1]

    # 20 shared (10 per stratum), the rest split alternately per stratum
    shared = pd.concat([g.head(N_SHARED // 2) for _, g in sample.groupby("stratum")])
    rest = sample.drop(shared.index)
    assign = {a: [shared] for a in ANNOTATORS}
    for _, g in rest.groupby("stratum"):
        for k, a in enumerate(ANNOTATORS):
            assign[a].append(g.iloc[k::2])

    OUT.mkdir(exist_ok=True)
    sample.drop(columns=["marked"]).to_csv(OUT / "sample_key.csv", index=False)
    sizes = {"hit": int((papers["brands"].str.len() > 0).sum()), "nohit": candidate_nohit.population}
    (OUT / "strata_sizes.json").write_text(json.dumps(sizes))
    print("stratum population sizes:", sizes)
    for a, parts in assign.items():
        df = pd.concat(parts).sample(frac=1, random_state=SEED)   # shuffle so strata are blind
        write_sheet(df, reg, OUT / f"labels_{a}.xlsx")
        print(f"{a}: {len(df)} papers ({(df.stratum == 'hit').sum()} hit / {(df.stratum == 'nohit').sum()} nohit, "
              f"{df.sample_id.isin(shared.sample_id).sum()} shared)")
