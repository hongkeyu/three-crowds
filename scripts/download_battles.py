"""Download the 140k Arena battles and keep only the columns needed for rating (drops text)."""
import sys
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from threecrowds.common import RAW  # noqa: E402

BASE = ("https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k/resolve/"
        "refs%2Fconvert%2Fparquet/default/train/{i:04d}.parquet")
KEEP = ["id", "model_a", "model_b", "winner", "language", "is_code", "timestamp"]

if __name__ == "__main__":
    out_dir = RAW / "arena"
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = []
    for i in range(7):
        tmp = out_dir / f"_shard{i}.parquet"
        print("downloading shard", i, flush=True)
        urllib.request.urlretrieve(BASE.format(i=i), tmp)
        tables.append(pq.read_table(tmp, columns=KEEP))
        tmp.unlink()                       # 230 MB each, we only need ~1% of it
    battles = pa.concat_tables(tables)
    pq.write_table(battles, out_dir / "battles_140k.parquet")
    print("rows:", battles.num_rows)
