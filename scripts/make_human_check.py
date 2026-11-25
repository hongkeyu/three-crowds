"""Human check sheet: the 20 shared papers, blank, for measuring human-vs-LLM agreement."""
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_label_sample import N_SHARED, SEED, highlight, write_sheet  # noqa: E402
from threecrowds.common import REGISTRY_YAML, ROOT  # noqa: E402
from threecrowds.registry import ModelRegistry  # noqa: E402

LABELS = ROOT / "labels"

if __name__ == "__main__":
    reg = ModelRegistry.from_yaml(REGISTRY_YAML)
    key = pd.read_csv(LABELS / "sample_key.csv")
    shared = pd.concat([g.head(N_SHARED // 2) for _, g in key.groupby("stratum")])  # same rule as the sampler
    m = shared["text"].map(lambda t: highlight(reg, t))
    shared = shared.assign(marked=m.str[0], detected=m.str[1]).sample(frac=1, random_state=SEED)
    write_sheet(shared, reg, LABELS / "labels_kevin.xlsx")
    # the full 120-paper human sheets are no longer needed; keep them out of the scoring glob
    old = LABELS / "manual_full"
    old.mkdir(exist_ok=True)
    for name in ["labels_osborn.xlsx"]:
        if (LABELS / name).exists():
            shutil.move(LABELS / name, old / name)
    print(f"labels/labels_kevin.xlsx: {len(shared)} papers ({(shared.stratum == 'hit').sum()} hit)")
