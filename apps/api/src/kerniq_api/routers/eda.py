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
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from None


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


# ---- seaborn-style plots
@router.get("/kde")
async def kde(dataset_id: uuid.UUID, column: str, db: DB, user: CurrentUser, version: Version = None, by: str | None = None) -> dict:
    table, meta = await _sample(db, dataset_id, version, user)
    return {**meta, **await _run(eda.kde, table, column, by)}


@router.get("/violin")
async def violin(dataset_id: uuid.UUID, column: str, db: DB, user: CurrentUser, version: Version = None, by: str | None = None) -> dict:
    table, meta = await _sample(db, dataset_id, version, user)
    return {**meta, **await _run(eda.violin, table, column, by)}


@router.get("/ecdf")
async def ecdf(dataset_id: uuid.UUID, column: str, db: DB, user: CurrentUser, version: Version = None, by: str | None = None) -> dict:
    table, meta = await _sample(db, dataset_id, version, user)
    return {**meta, **await _run(eda.ecdf, table, column, by)}


@router.get("/strip")
async def strip(dataset_id: uuid.UUID, column: str, db: DB, user: CurrentUser, version: Version = None, by: str | None = None) -> dict:
    table, meta = await _sample(db, dataset_id, version, user)
    return {**meta, **await _run(eda.strip, table, column, by)}


@router.get("/bar")
async def bar(dataset_id: uuid.UUID, x: str, db: DB, user: CurrentUser, version: Version = None,
              y: str | None = None, hue: str | None = None) -> dict:
    table, meta = await _sample(db, dataset_id, version, user)
    return {**meta, **await _run(eda.bar, table, x, y, hue)}


@router.get("/line")
async def line(dataset_id: uuid.UUID, x: str, y: str, db: DB, user: CurrentUser, version: Version = None, hue: str | None = None) -> dict:
    table, meta = await _sample(db, dataset_id, version, user)
    return {**meta, **await _run(eda.line, table, x, y, hue)}


@router.get("/regression")
async def regression(dataset_id: uuid.UUID, x: str, y: str, db: DB, user: CurrentUser, version: Version = None) -> dict:
    table, meta = await _sample(db, dataset_id, version, user)
    return {**meta, **await _run(eda.regression, table, x, y)}


@router.get("/joint")
async def joint(dataset_id: uuid.UUID, x: str, y: str, db: DB, user: CurrentUser, version: Version = None, hue: str | None = None) -> dict:
    table, meta = await _sample(db, dataset_id, version, user)
    return {**meta, **await _run(eda.joint, table, x, y, hue)}


@router.get("/pair")
async def pair(dataset_id: uuid.UUID, db: DB, user: CurrentUser, columns: Annotated[list[str], Query(max_length=5)],
               version: Version = None, hue: str | None = None) -> dict:
    table, meta = await _sample(db, dataset_id, version, user)
    return {**meta, **await _run(eda.pair, table, columns, hue)}


@router.get("/cluster-correlation")
async def cluster_correlation(dataset_id: uuid.UUID, db: DB, user: CurrentUser, version: Version = None,
                              method: Annotated[str, Query(pattern="^(pearson|spearman)$")] = "pearson") -> dict:
    table, meta = await _sample(db, dataset_id, version, user)
    return {**meta, **await _run(eda.cluster_correlation, table, method)}


@router.get("/qq")
async def qq(dataset_id: uuid.UUID, column: str, db: DB, user: CurrentUser, version: Version = None) -> dict:
    table, meta = await _sample(db, dataset_id, version, user)
    return {**meta, **await _run(eda.qq, table, column)}


@router.get("/crosstab")
async def crosstab(dataset_id: uuid.UUID, x: str, y: str, db: DB, user: CurrentUser, version: Version = None,
                   normalize: Annotated[str, Query(pattern="^(none|row|all)$")] = "none") -> dict:
    table, meta = await _sample(db, dataset_id, version, user)
    return {**meta, **await _run(eda.crosstab, table, x, y, normalize)}


@router.get("/missing")
async def missing(dataset_id: uuid.UUID, db: DB, user: CurrentUser, version: Version = None) -> dict:
    table, meta = await _sample(db, dataset_id, version, user)
    return {**meta, **await _run(eda.missing_map, table)}


@router.get("/timeseries")
async def timeseries(dataset_id: uuid.UUID, time: str, db: DB, user: CurrentUser, version: Version = None,
                     value: str | None = None, freq: Annotated[str, Query(pattern="^(auto|hour|day|week|month)$")] = "auto") -> dict:
    table, meta = await _sample(db, dataset_id, version, user)
    return {**meta, **await _run(eda.timeseries, table, time, value, freq)}


@router.get("/text")
async def text(dataset_id: uuid.UUID, column: str, db: DB, user: CurrentUser, version: Version = None) -> dict:
    table, meta = await _sample(db, dataset_id, version, user)
    return {**meta, **await _run(eda.text_stats, table, column)}


@router.get("/quality")
async def quality(dataset_id: uuid.UUID, db: DB, user: CurrentUser, version: Version = None, target: str | None = None) -> dict:
    table, meta = await _sample(db, dataset_id, version, user)
    if target and target not in table.column_names:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Column '{target}' not found")
    return {**meta, **await _run(eda.quality, table, target)}


@router.get("/drift")
async def drift(dataset_id: uuid.UUID, base: int, db: DB, user: CurrentUser, version: Version = None) -> dict:
    """Compare one version with an earlier one, column by column."""
    before, mb = await _sample(db, dataset_id, base, user)
    after, ma = await _sample(db, dataset_id, version, user)
    return {"base": mb, "compare": ma, **await _run(eda.drift, before, after)}


images = APIRouter(prefix="/datasets/{dataset_id}/images", tags=["eda"])


async def _image_zip(db, dataset_id, version, user) -> Path:
    from kerniq_api.models import DatasetFormat

    ds = await _get_dataset(db, dataset_id, user)
    if ds.format != DatasetFormat.images:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "This works on image datasets")
    return Path(_version(ds, version).storage_path)


@images.get("/overview")
async def image_overview(dataset_id: uuid.UUID, db: DB, user: CurrentUser, version: Version = None,
                         per_class: Annotated[int, Query(ge=1, le=24)] = 8) -> dict:
    from kerniq_api import imageeda

    return await _run(imageeda.overview, await _image_zip(db, dataset_id, version, user), per_class)


@images.get("/file")
async def image_file(dataset_id: uuid.UUID, name: str, db: DB, user: CurrentUser, version: Version = None):
    from fastapi import Response

    from kerniq_api import imageeda

    data, ctype = await _run(imageeda.read_image, await _image_zip(db, dataset_id, version, user), name)
    return Response(data, media_type=ctype, headers={"Cache-Control": "private, max-age=3600", "X-Content-Type-Options": "nosniff",
                                                     "Content-Security-Policy": "default-src 'none'"})
