"""Read a dataset file into rows and turn them into TRL training records (formats in kerniq_api.ftformat)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from kerniq_api.ftformat import convert

MAX_ROWS = 2_000_000


def read_rows(path: Path, fmt: str, limit: int | None = None) -> list[dict]:
    if fmt == "jsonl":
        rows = []
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
                    if limit and len(rows) >= limit:
                        break
        return rows
    if fmt == "json":
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data if isinstance(data, list) else data.get("data") or data.get("rows") or []
    elif fmt in ("csv", "tsv"):
        rows = pd.read_csv(path, sep="\t" if fmt == "tsv" else ",", nrows=limit).to_dict("records")
    elif fmt == "parquet":
        rows = pd.read_parquet(path).to_dict("records")
    elif fmt == "excel":
        rows = pd.read_excel(path, nrows=limit).to_dict("records")
    elif fmt == "text":
        # One example per blank-line-separated block.
        rows = [{"text": block.strip()} for block in path.read_text(encoding="utf-8").split("\n\n") if block.strip()]
    else:
        raise ValueError(f"Fine-tuning reads JSONL, JSON, CSV, TSV, Parquet, Excel or text files, not {fmt}")
    if len(rows) > MAX_ROWS:
        raise ValueError(f"{len(rows):,} rows; the limit is {MAX_ROWS:,}")
    return rows[:limit] if limit else rows


def load_records(path: Path, fmt: str, cfg: dict) -> tuple[str, list[dict], int]:
    data = cfg.get("data") or {}
    return convert(read_rows(path, fmt), data.get("format", "auto"), data.get("columns"), cfg.get("method", "sft"), data.get("system_prompt", ""))
