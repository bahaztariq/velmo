"""Exploratory data analysis endpoints for tabular datasets."""

import uuid
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, status
from fastapi.concurrency import run_in_threadpool

from kerniq_api import eda
from kerniq_api.deps import DB, CurrentUser
from kerniq_api.profiling import TABULAR
from kerniq_api.routers.datasets import _get_dataset, _version

router = APIRouter(prefix="/datasets/{dataset_id}/eda", tags=["eda"])


async def _sample(db, dataset_id, version, user):
    ds = await _get_dataset(db, dataset_id, user)
    if ds.format not in TABULAR:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Exploration works on tabular datasets")
    v = _version(ds, version)
    table, scanned, sampled = await run_in_threadpool(eda.load_sample, Path(v.storage_path), ds.format)
    meta = {"rows_used": table.num_rows, "rows_scanned": scanned, "sampled": sampled,
            "total_rows": v.row_count, "version": v.version}
    return table, meta


async def _run(fn, *args):
    try:
        return await run_in_threadpool(fn, *args)
    except KeyError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Column {exc} not found") from None


Version = Annotated[int | None, Query()]


@router.get("/summary")
async def summary(dataset_id: uuid.UUID, db: DB, user: CurrentUser, version: Version = None) -> dict:
    table, meta = await _sample(db, dataset_id, version, user)
    return {**meta, "columns": await _run(eda.summary, table)}


@router.get("/histogram")
async def histogram(dataset_id: uuid.UUID, column: str, db: DB, user: CurrentUser, version: Version = None,
                    bins: Annotated[int, Query(ge=1, le=200)] = 30) -> dict:
    table, meta = await _sample(db, dataset_id, version, user)
    return {**meta, **await _run(eda.histogram, table, column, bins)}


@router.get("/value-counts")
async def value_counts(dataset_id: uuid.UUID, column: str, db: DB, user: CurrentUser, version: Version = None) -> dict:
    table, meta = await _sample(db, dataset_id, version, user)
    return {**meta, **await _run(eda.value_counts, table, column)}


@router.get("/correlation")
async def correlation(dataset_id: uuid.UUID, db: DB, user: CurrentUser, version: Version = None,
                      method: Annotated[str, Query(pattern="^(pearson|spearman)$")] = "pearson") -> dict:
    table, meta = await _sample(db, dataset_id, version, user)
    return {**meta, **await _run(eda.correlation, table, method)}


@router.get("/scatter")
async def scatter(dataset_id: uuid.UUID, x: str, y: str, db: DB, user: CurrentUser, version: Version = None,
                  color: str | None = None) -> dict:
    table, meta = await _sample(db, dataset_id, version, user)
    return {**meta, **await _run(eda.scatter, table, x, y, color)}


@router.get("/boxplot")
async def boxplot(dataset_id: uuid.UUID, column: str, db: DB, user: CurrentUser, version: Version = None,
                  by: str | None = None) -> dict:
    table, meta = await _sample(db, dataset_id, version, user)
    return {**meta, **await _run(eda.boxplot, table, column, by)}


@router.get("/outliers")
async def outliers(dataset_id: uuid.UUID, db: DB, user: CurrentUser, version: Version = None) -> dict:
    table, meta = await _sample(db, dataset_id, version, user)
    return {**meta, "columns": await _run(eda.outliers, table)}
