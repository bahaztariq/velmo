"""Load a dataset file into pandas."""

from pathlib import Path

import pandas as pd

MAX_ROWS = 5_000_000


def load_frame(path: Path, fmt: str, max_rows: int | None = None) -> pd.DataFrame:
    if fmt in ("csv", "tsv"):
        df = pd.read_csv(path, sep="\t" if fmt == "tsv" else ",", nrows=max_rows, engine="pyarrow" if max_rows is None else "c")
    elif fmt == "parquet":
        df = pd.read_parquet(path)
    elif fmt == "jsonl":
        df = pd.read_json(path, lines=True, nrows=max_rows)
    elif fmt == "json":
        df = pd.read_json(path)
    elif fmt == "excel":
        df = pd.read_excel(path, nrows=max_rows)
    else:
        raise ValueError(f"Classic ML needs tabular data, not {fmt}")
    if max_rows is not None:
        df = df.head(max_rows)
    if len(df) > MAX_ROWS:
        raise ValueError(f"Dataset has {len(df):,} rows; classic ML training is limited to {MAX_ROWS:,}")
    return df
