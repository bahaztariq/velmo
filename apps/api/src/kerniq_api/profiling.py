"""Read dataset files in bounded memory: format detection, profiles and paginated previews.

Tabular formats are read in record batches with PyArrow, so large files are never
loaded whole into API memory.
"""

import json
import statistics
import zipfile
from collections import Counter
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.json as pajson
import pyarrow.parquet as pq

from kerniq_api.models import DatasetFormat

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}
EXT_FORMAT = {
    ".csv": DatasetFormat.csv, ".tsv": DatasetFormat.tsv, ".json": DatasetFormat.json,
    ".jsonl": DatasetFormat.jsonl, ".ndjson": DatasetFormat.jsonl, ".parquet": DatasetFormat.parquet,
    ".xlsx": DatasetFormat.excel, ".xlsm": DatasetFormat.excel, ".txt": DatasetFormat.text,
    ".zip": DatasetFormat.images,
}
TABULAR = {DatasetFormat.csv, DatasetFormat.tsv, DatasetFormat.jsonl, DatasetFormat.parquet,
           DatasetFormat.json, DatasetFormat.excel}
BATCH_BYTES = 8 * 1024 * 1024
MAX_PREVIEW = 500


class UnsupportedFormat(ValueError):
    pass


def detect_format(filename: str) -> DatasetFormat:
    ext = PurePosixPath(filename.lower()).suffix
    if ext not in EXT_FORMAT:
        raise UnsupportedFormat(
            f"Unsupported file type '{ext or filename}'. Use CSV, TSV, JSON, JSONL, Parquet, "
            "Excel (.xlsx), text (.txt) or a .zip of images in class folders.")
    return EXT_FORMAT[ext]


# ------------------------------------------------------------------ tabular batches

def _json_array_batches(path: Path) -> Iterator[pa.RecordBatch]:
    # A top-level JSON array can't be streamed by pyarrow; it is read once and
    # capped by the upload limit. JSONL is the streaming-friendly alternative.
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        data = next((v for v in data.values() if isinstance(v, list)), [data])
    if not isinstance(data, list):
        raise UnsupportedFormat("JSON file must contain an array of records")
    for i in range(0, len(data), 10_000):
        yield pa.RecordBatch.from_pylist([r if isinstance(r, dict) else {"value": r}
                                          for r in data[i:i + 10_000]])


def _excel_batches(path: Path) -> Iterator[pa.RecordBatch]:
    from openpyxl import load_workbook

    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = wb.worksheets[0].iter_rows(values_only=True)
        header = next(rows, None)
        if header is None:
            return
        cols = [str(h) if h is not None else f"column_{i + 1}" for i, h in enumerate(header)]
        buf: list[tuple] = []
        for row in rows:
            buf.append(row)
            if len(buf) == 5000:
                yield _rows_to_batch(cols, buf)
                buf = []
        if buf:
            yield _rows_to_batch(cols, buf)
    finally:
        wb.close()


def _rows_to_batch(cols: list[str], rows: list[tuple]) -> pa.RecordBatch:
    arrays = []
    for i in range(len(cols)):
        values = [r[i] if i < len(r) else None for r in rows]
        try:
            arrays.append(pa.array(values))
        except (pa.ArrowInvalid, pa.ArrowTypeError):
            arrays.append(pa.array([None if v is None else str(v) for v in values]))
    return pa.RecordBatch.from_arrays(arrays, names=cols)


def iter_batches(path: Path, fmt: DatasetFormat) -> Iterator[pa.RecordBatch]:
    if fmt in (DatasetFormat.csv, DatasetFormat.tsv):
        parse = pacsv.ParseOptions(delimiter="\t" if fmt == DatasetFormat.tsv else ",")
        reader = pacsv.open_csv(path, read_options=pacsv.ReadOptions(block_size=BATCH_BYTES),
                                parse_options=parse)
        yield from reader
    elif fmt == DatasetFormat.parquet:
        yield from pq.ParquetFile(path).iter_batches(batch_size=10_000)
    elif fmt == DatasetFormat.jsonl:
        yield from pajson.read_json(
            path, read_options=pajson.ReadOptions(block_size=BATCH_BYTES)).to_batches()
    elif fmt == DatasetFormat.json:
        yield from _json_array_batches(path)
    elif fmt == DatasetFormat.excel:
        yield from _excel_batches(path)
    else:
        raise UnsupportedFormat(f"{fmt} is not tabular")


def _type_name(t: pa.DataType) -> str:
    if pa.types.is_integer(t):
        return "integer"
    if pa.types.is_floating(t) or pa.types.is_decimal(t):
        return "float"
    if pa.types.is_boolean(t):
        return "boolean"
    if pa.types.is_temporal(t):
        return "datetime"
    if pa.types.is_string(t) or pa.types.is_large_string(t):
        return "string"
    return str(t)


# ------------------------------------------------------------------ profiles

def profile_tabular(path: Path, fmt: DatasetFormat) -> tuple[int, dict]:
    rows = 0
    schema: pa.Schema | None = None
    nulls: Counter[str] = Counter()
    for batch in iter_batches(path, fmt):
        schema = schema or batch.schema
        rows += batch.num_rows
        for name, col in zip(batch.schema.names, batch.columns, strict=True):
            nulls[name] += col.null_count
    columns = [] if schema is None else [
        {"name": f.name, "type": _type_name(f.type), "missing": nulls[f.name],
         "missing_pct": round(100 * nulls[f.name] / rows, 2) if rows else 0.0}
        for f in schema]
    return rows, {"kind": "tabular", "columns": columns,
                  "missing_cells": sum(nulls.values())}


def profile_text(path: Path) -> tuple[int, dict]:
    lengths: list[int] = []
    words = 0
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            lengths.append(len(line))
            words += len(line.split())
    stats = {"kind": "text", "lines": len(lengths), "whitespace_tokens": words}
    if lengths:
        stats |= {"min_chars": min(lengths), "max_chars": max(lengths),
                  "mean_chars": round(statistics.fmean(lengths), 1),
                  "median_chars": statistics.median(lengths)}
    return len(lengths), stats


def profile_images(path: Path) -> tuple[int, dict]:
    """Zip of images; the parent folder name of each image is its class."""
    classes: Counter[str] = Counter()
    exts: Counter[str] = Counter()
    try:
        with zipfile.ZipFile(path) as zf:
            for info in zf.infolist():
                p = PurePosixPath(info.filename)
                if info.is_dir() or p.name.startswith(".") or "__MACOSX" in p.parts:
                    continue
                if p.suffix.lower() not in IMAGE_EXT:
                    continue
                exts[p.suffix.lower()] += 1
                classes[p.parent.name if p.parent.name else "(unlabeled)"] += 1
    except zipfile.BadZipFile as exc:
        raise UnsupportedFormat("The .zip file is damaged or not a zip") from exc
    total = sum(classes.values())
    if total == 0:
        raise UnsupportedFormat("No images found in the .zip")
    return total, {"kind": "images", "classes": dict(classes.most_common()),
                   "extensions": dict(exts)}


def profile(path: Path, fmt: DatasetFormat) -> tuple[int | None, dict]:
    if fmt in TABULAR:
        return profile_tabular(path, fmt)
    if fmt == DatasetFormat.text:
        return profile_text(path)
    if fmt == DatasetFormat.images:
        return profile_images(path)
    return None, {}


# ------------------------------------------------------------------ previews

def _jsonable(v):
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    return str(v)


def preview(path: Path, fmt: DatasetFormat, offset: int, limit: int) -> tuple[list[str], list[list]]:
    limit = max(1, min(limit, MAX_PREVIEW))
    if fmt == DatasetFormat.text:
        rows, seen = [], 0
        with path.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                if seen >= offset:
                    rows.append([line.rstrip("\n")])
                    if len(rows) == limit:
                        break
                seen += 1
        return ["text"], rows
    if fmt == DatasetFormat.images:
        rows, seen = [], 0
        with zipfile.ZipFile(path) as zf:
            for info in zf.infolist():
                p = PurePosixPath(info.filename)
                if info.is_dir() or p.suffix.lower() not in IMAGE_EXT or "__MACOSX" in p.parts:
                    continue
                if seen >= offset:
                    rows.append([info.filename, p.parent.name, info.file_size])
                    if len(rows) == limit:
                        break
                seen += 1
        return ["file", "class", "bytes"], rows

    columns: list[str] = []
    rows: list[list] = []
    skipped = 0
    for batch in iter_batches(path, fmt):
        columns = columns or batch.schema.names
        if skipped + batch.num_rows <= offset:
            skipped += batch.num_rows
            continue
        start = max(0, offset - skipped)
        part = batch.slice(start, limit - len(rows))
        cols = [c.to_pylist() for c in part.columns]
        rows.extend([[_jsonable(c[i]) for c in cols] for i in range(part.num_rows)])
        skipped += batch.num_rows
        if len(rows) >= limit:
            break
    return columns, rows
