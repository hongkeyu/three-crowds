"""Score the manual labels -> extractor precision / recall + inter-annotator agreement.

Reads labels/labels_<annotator>.xlsx (WRONG / MISSED columns; labels_llm.xlsx is written by llm_label.py).
For each (paper, label):
    detected & not WRONG   -> true positive
    detected & WRONG       -> false positive
    MISSED                 -> false negative
Recall is weighted by stratum size (labels/strata_sizes.json); papers that mention neither
a registry model nor "LLM"/"language model" are assumed to contain no misses.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from threecrowds.common import REGISTRY_YAML, ROOT  # noqa: E402
from threecrowds.registry import ModelRegistry  # noqa: E402

LABELS = ROOT / "labels"


def split(cell) -> set[str]:
    if cell is None or str(cell).strip() == "":
        return set()
    return {x.strip().lower() for x in str(cell).replace(";", ",").split(",") if x.strip()}


def read_annotator(path: Path, valid: set[str]) -> pd.DataFrame:
    ws = load_workbook(path, read_only=True)["label"]
    rows = []
    for sid, _, _, detected, wrong, missed, notes in ws.iter_rows(min_row=2, values_only=True):
        det, wr, mi = split(detected), split(wrong), split(missed)
        for bad in (wr | mi) - valid:
            print(f"  ! {path.name} {sid}: unknown label {bad!r} (see sheet 'families')")
        if wr - det:
            print(f"  ! {path.name} {sid}: WRONG lists labels that were not detected: {wr - det}")
        rows.append({"sample_id": sid, "detected": det, "wrong": wr & det, "missed": mi - det,
                     "notes": notes})
    df = pd.DataFrame(rows)
    df["annotator"] = path.stem.removeprefix("labels_")
    return df


def counts(df: pd.DataFrame) -> pd.DataFrame:
    """Per paper: tp, fp, fn."""
    return df.assign(tp=[len(d - w) for d, w in zip(df.detected, df.wrong)],
                     fp=df.wrong.map(len), fn=df.missed.map(len))


def cohen_kappa(a: list[int], b: list[int]) -> float:
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


if __name__ == "__main__":
    reg = ModelRegistry.from_yaml(REGISTRY_YAML)
    valid = set(reg.families) | set(reg.brands)
    key = pd.read_csv(LABELS / "sample_key.csv")[["sample_id", "id", "stratum"]]
    sizes = json.loads((LABELS / "strata_sizes.json").read_text())

    ann = pd.concat([read_annotator(p, valid) for p in sorted(LABELS.glob("labels_*.xlsx"))])
    ann = counts(ann).merge(key, on="sample_id")
    done = ann[(ann.wrong.map(len) + ann.missed.map(len) > 0) | ann.notes.notna()]
    print(f"rows with any input: {len(done)} / {len(ann)}  (empty rows count as 'all correct, nothing missed')")

    # ---------------------------------------------------------------- agreement on shared papers
    shared = ann.groupby("sample_id").filter(lambda g: g.annotator.nunique() > 1)
    filled = {a for a, g in ann.groupby("annotator")
              if ((g.wrong.map(len) + g.missed.map(len)) > 0).any() or g.notes.notna().any()}
    blank = set(shared.annotator) - filled
    if blank:
        print(f"inter-annotator: sheet(s) {sorted(blank)} not filled in yet -> agreement not computed")
        shared = shared.iloc[0:0]
    a_items, b_items = [], []
    for sid, g in shared.groupby("sample_id"):
        r = g.set_index("annotator")
        names = list(r.index)
        truth = {n: (r.loc[n, "detected"] - r.loc[n, "wrong"]) | r.loc[n, "missed"] for n in names}
        for label in sorted(set().union(*truth.values(), r.iloc[0]["detected"])):
            a_items.append(int(label in truth[names[0]]))
            b_items.append(int(label in truth[names[1]]))
    if a_items:
        print(f"inter-annotator: {len(shared.sample_id.unique())} shared papers, {len(a_items)} (paper, label) "
              f"decisions, agreement {np.mean(np.equal(a_items, b_items)):.1%}, Cohen's kappa = "
              f"{cohen_kappa(a_items, b_items):.2f}")

    # one judgement per paper for the metrics. If the LLM annotator labelled everything, it is the
    # primary source and the human sheets only serve as the agreement check above.
    primary = "llm" if "llm" in set(ann.annotator) else ann.annotator.min()
    one = pd.concat([ann[ann.annotator == primary], ann[ann.annotator != primary]]).drop_duplicates("sample_id")
    print(f"metrics computed on annotator '{primary}' ({(one.annotator == primary).sum()} papers)")

    def boot(df: pd.DataFrame, stat, rounds=2000, seed=0):
        rng = np.random.default_rng(seed)
        vals = [stat(df.iloc[rng.integers(0, len(df), len(df))]) for _ in range(rounds)]
        return np.nanpercentile(vals, [2.5, 97.5])

    hit = one[one.stratum == "hit"]
    prec = lambda d: d.tp.sum() / (d.tp.sum() + d.fp.sum())          # noqa: E731
    lo, hi = boot(hit, prec)
    print(f"\nprecision (hit stratum, n={len(hit)} papers): {prec(hit):.1%}  [95% CI {lo:.1%}, {hi:.1%}]")

    def weighted_recall(d):
        tp = fn = 0.0
        for s, g in d.groupby("stratum"):
            w = sizes[s] / len(g)
            tp += w * g.tp.sum()
            fn += w * g.fn.sum()
        return tp / (tp + fn) if tp + fn else np.nan
    lo, hi = boot(one, weighted_recall)
    for s, g in one.groupby("stratum"):
        print(f"recall within {s:<5} stratum (n={len(g)}): {g.tp.sum() / max(g.tp.sum() + g.fn.sum(), 1):.1%}"
              f"   misses: {g.fn.sum()}")
    print(f"recall, weighted by stratum size {sizes}: {weighted_recall(one):.1%}  [95% CI {lo:.1%}, {hi:.1%}]")

    # ---------------------------------------------------------------- per brand
    rows = []
    for r in one.itertuples():
        for lab in r.detected:
            rows.append((reg.brand_of(lab) if lab in reg.families else lab, "fp" if lab in r.wrong else "tp"))
        for lab in r.missed:
            rows.append((reg.brand_of(lab) if lab in reg.families else lab, "fn"))
    pb = pd.DataFrame(rows, columns=["brand", "kind"]).value_counts().unstack(fill_value=0)
    for c in ["tp", "fp", "fn"]:
        pb[c] = pb.get(c, 0)
    pb["precision"] = pb.tp / (pb.tp + pb.fp)
    pb["recall_unweighted"] = pb.tp / (pb.tp + pb.fn)
    print("\nper brand:\n", pb.sort_values("tp", ascending=False).round(2).to_string())
    pb.to_csv(LABELS / "scores_per_brand.csv")

    errs = one[(one.fp > 0) | (one.fn > 0)][["sample_id", "id", "annotator", "wrong", "missed", "notes"]]
    errs.to_csv(LABELS / "errors.csv", index=False)
    print(f"\n{len(errs)} papers with errors -> labels/errors.csv (use them to fix registry.yaml)")
