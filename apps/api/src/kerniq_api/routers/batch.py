"""Batch predictions: run a finished classic model over a whole file or dataset, and keep the result
as a new dataset in the same project (input columns plus prediction and probability columns)."""

import shutil
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from kerniq_api import jobs, profiling, storage
from kerniq_api.config import get_settings
from kerniq_api.deps import DB, CurrentUser
from kerniq_api.imports import _sha256
from kerniq_api.models import Dataset, DatasetFormat, DatasetVersion
from kerniq_api.routers.datasets import _version
from kerniq_api.routers.experiments import _model_artifact, get_experiment
from kerniq_api.schemas import DatasetOut

router = APIRouter(tags=["predictions"])


@router.post("/experiments/{experiment_id}/predict-batch", response_model=DatasetOut, status_code=201)
async def predict_batch(experiment_id: uuid.UUID, db: DB, user: CurrentUser,
                        file: Annotated[UploadFile | None, File()] = None,
                        dataset_id: Annotated[uuid.UUID | None, Form()] = None,
                        name: Annotated[str | None, Form(max_length=200)] = None) -> Dataset:
    exp = await get_experiment(db, experiment_id, user)
    art = await _model_artifact(db, exp)
    if art.format != "joblib":
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Batch prediction works with classic ML models")
    if exp.task == "forecasting":
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "A forecasting model predicts the next periods, not rows of a table")
    if (file is None) == (dataset_id is None):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Send either a file or a dataset")
    work = get_settings().data_dir / "data" / "cache" / "batch" / uuid.uuid4().hex
    try:
        if file is not None:
            try:
                fmt = profiling.detect_format(file.filename or "")
            except profiling.UnsupportedFormat as exc:
                raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, str(exc)) from None
            src = work / storage.safe_name(file.filename or "input.csv")
            try:
                await storage.save_upload(file, src)
            except storage.UploadTooLarge:
                raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "File exceeds the upload limit") from None
            source_name = Path(file.filename or "file").stem
        else:
            src_ds = await db.get(Dataset, dataset_id)
            if src_ds is None or src_ds.project_id != exp.project_id:
                raise HTTPException(status.HTTP_404_NOT_FOUND, "Dataset not found in this project")
            fmt = src_ds.format
            src = Path(_version(src_ds, None).storage_path)
            source_name = src_ds.name
        if fmt not in profiling.TABULAR:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Predictions need a table (CSV, Parquet, JSON or Excel)")
        ds = Dataset(project_id=exp.project_id, name=(name or f"{source_name} predictions ({exp.name})")[:200],
                     description=f"Predictions from run {exp.name}", format=DatasetFormat.parquet, created_by=user.id)
        db.add(ds)
        await db.flush()
        dest = storage.version_path(exp.project_id, ds.id, 1, "predictions.parquet")
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            res = await run_in_threadpool(jobs.run_sync, "kerniq.classic.predict_file", [art.path, str(src), fmt.value, str(dest)], "classic", 3600)
        except TimeoutError:
            raise HTTPException(status.HTTP_504_GATEWAY_TIMEOUT, "No classic worker finished in time. Is it running?") from None
        except Exception as exc:  # noqa: BLE001 - the worker's message says which columns are missing
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"Prediction failed: {exc}"[:600]) from None
        rows, prof = await run_in_threadpool(profiling.profile, dest, DatasetFormat.parquet)
        prof["source"] = {"type": "predictions", "ref": str(exp.id)}
        db.add(DatasetVersion(dataset_id=ds.id, version=1, original_filename="predictions.parquet", storage_path=str(dest),
                              size_bytes=dest.stat().st_size, sha256=await run_in_threadpool(_sha256, dest), row_count=rows or res.get("rows"),
                              profile=prof, created_by=user.id))
        await db.commit()
        await db.refresh(ds, ["versions"])
        return ds
    except BaseException:
        await db.rollback()
        raise
    finally:
        shutil.rmtree(work, ignore_errors=True)
