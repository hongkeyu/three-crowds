"""LLM annotator: label the 200-paper sample with Claude Fable 5.2 (via `hermes chat`, no tools).

Same instructions as the human sheet. Output: labels/labels_llm.xlsx (all 200 unique papers),
plus labels/raw_llm/*.json with every raw response for auditing.

The LLM is a *second annotator*, not ground truth: the 20 shared papers are re-labelled by
a human (labels/labels_kevin.xlsx) and score_labels.py reports human-vs-LLM agreement.
"""
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_label_sample import highlight, write_sheet  # noqa: E402
from threecrowds.common import REGISTRY_YAML, ROOT  # noqa: E402
from threecrowds.registry import ModelRegistry  # noqa: E402

MODEL = "claude-fable-5-2"
HERMES = Path.home() / ".hermes/hermes-agent/venv/bin/hermes"
LABELS = ROOT / "labels"
RAW = LABELS / "raw_llm"
BATCH, WORKERS = 20, 3

PROMPT = """You are annotating arXiv abstracts to measure the precision and recall of a regex-based
LLM-name extractor. Valid labels (brand: families; a brand label = version-less mention):
{labels}

Rules:
- Detections are marked 【matched text → label】 in the text.
- WRONG: labels in "detected" that are wrong (not an LLM in this context, or the wrong family).
- MISSED: labels of models from the list above that ARE mentioned but were not detected.
  Use the family label if a version is identifiable, else the brand label.
- Only the brands listed count. Ignore other models (BERT, T5, Vicuna, ...).
- A model counts as mentioned even if only a baseline or named in passing.
- Generic phrases that are not a model name ("Llama-style architecture" counts as llama brand;
  "OpenAI" the company alone does not count).

Return ONLY a JSON array, one object per paper, no prose:
[{{"sample_id": "S000", "wrong": [], "missed": [], "note": ""}}, ...]

Papers:
{papers}"""


def label_list(reg: ModelRegistry) -> str:
    return "\n".join(f"- {b.name}: {', '.join(b.families)}" for b in reg.brands.values())


def parse_last_json_array(stdout: str) -> list[dict] | None:
    """The CLI streams the answer and then prints it again, so stdout can hold a truncated
    copy followed by the full one. Return the last '[{...}]' that parses as JSON."""
    dec = json.JSONDecoder()
    for m in reversed(list(re.finditer(r"\[\s*\{", stdout))):
        try:
            obj, _ = dec.raw_decode(stdout[m.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, list) and obj and all(isinstance(x, dict) for x in obj):
            return obj
    return None


def call(batch_no: int, prompt: str) -> list[dict]:
    out_path = RAW / f"batch_{batch_no:02d}.json"
    if out_path.exists():                                   # resume: don't pay twice
        return json.loads(out_path.read_text())
    for attempt in range(3):
        res = subprocess.run([str(HERMES), "chat", "-Q", "-m", MODEL, "-t", "none", "--max-turns", "1",
                              "-q", prompt], capture_output=True, text=True, timeout=600)
        rows = parse_last_json_array(res.stdout)
        if rows is not None:
            out_path.write_text(json.dumps(rows, indent=1))
            return rows
        print(f"  batch {batch_no}: unparseable response (attempt {attempt + 1})", flush=True)
    raise RuntimeError(f"batch {batch_no} failed:\n{res.stdout[-2000:]}\n{res.stderr[-1000:]}")


if __name__ == "__main__":
    reg = ModelRegistry.from_yaml(REGISTRY_YAML)
    key = pd.read_csv(LABELS / "sample_key.csv")
    marked = key["text"].map(lambda t: highlight(reg, t))
    key["marked"], key["detected"] = marked.str[0], marked.str[1]
    RAW.mkdir(parents=True, exist_ok=True)

    jobs = []
    for i in range(0, len(key), BATCH):
        chunk = key.iloc[i:i + BATCH]
        papers = "\n\n".join(f"[{r.sample_id}] detected: {', '.join(r.detected) or '(none)'}\n{r.marked}"
                             for r in chunk.itertuples())
        jobs.append((i // BATCH, PROMPT.format(labels=label_list(reg), papers=papers)))

    with ThreadPoolExecutor(WORKERS) as pool:
        results = list(pool.map(lambda j: call(*j), jobs))
    ans = pd.DataFrame([r for rows in results for r in rows]).drop_duplicates("sample_id")
    missing = set(key.sample_id) - set(ans.sample_id)
    print(f"labelled {len(ans)} / {len(key)} papers; missing: {sorted(missing) or 'none'}")

    df = key.merge(ans, on="sample_id", how="left")
    write_sheet(df, reg, LABELS / "labels_llm.xlsx",
                prefill={r.sample_id: (", ".join(r.wrong or []), ", ".join(r.missed or []), r.note or "")
                         for r in ans.itertuples()})
    print("wrote", LABELS / "labels_llm.xlsx")
