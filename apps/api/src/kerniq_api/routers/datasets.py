"""Dataset upload, versions, previews and downloads."""

import mimetypes
import uuid
import zipfile
from pathlib import Path, PurePosixPath
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from sqlalchemy import func, select

from kerniq_api import profiling, storage
from kerniq_api.deps import DB, CurrentUser, require_project, require_workspace
from kerniq_api.models import Dataset, DatasetFormat, DatasetVersion, Project, User
from kerniq_api.schemas import DatasetOut, DatasetPatch, Preview

router = APIRouter(tags=["datasets"])


async def _get_dataset(db, dataset_id: uuid.UUID, user: User) -> Dataset:
    ds = await db.get(Dataset, dataset_id)
    if ds is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Dataset not found")
    try:
        await require_project(db, ds.project_id, user)
    except HTTPException:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Dataset not found") from None
    return ds


def _version(ds: Dataset, version: int | None) -> DatasetVersion:
    if not ds.versions:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Dataset has no versions")
    if version is None:
        return ds.versions[-1]
    for v in ds.versions:
        if v.version == version:
            return v
    raise HTTPException(status.HTTP_404_NOT_FOUND, f"Version {version} not found")


async def _store_version(db, project: Project, ds: Dataset, upload: UploadFile, version: int,
                         user: User) -> DatasetVersion:
    dest = storage.version_path(project.id, ds.id, version, upload.filename or "upload")
    try:
        size, sha = await storage.save_upload(upload, dest)
    except storage.UploadTooLarge:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "File exceeds the upload limit") from None
    try:
        rows, prof = await run_in_threadpool(profiling.profile, dest, ds.format)
    except Exception as exc:  # noqa: BLE001 - any parse failure is a bad upload
        dest.unlink(missing_ok=True)
        msg = str(exc) if isinstance(exc, profiling.UnsupportedFormat) else (
            f"Could not read this file as {ds.format.value}: {type(exc).__name__}: {exc}")
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, msg[:500]) from None
    v = DatasetVersion(dataset_id=ds.id, version=version,
                       original_filename=storage.safe_name(upload.filename or "upload"),
                       storage_path=str(dest), size_bytes=size, sha256=sha, row_count=rows,
                       profile=prof, created_by=user.id)
    db.add(v)
    return v


@router.get("/projects/{project_id}/datasets", response_model=list[DatasetOut])
async def list_datasets(project_id: uuid.UUID, db: DB, user: CurrentUser) -> list[Dataset]:
    await require_project(db, project_id, user)
    return list(await db.scalars(select(Dataset).where(Dataset.project_id == project_id)
                                 .order_by(Dataset.updated_at.desc())))


@router.get("/workspaces/{workspace_id}/datasets", response_model=list[DatasetOut])
async def list_workspace_datasets(workspace_id: uuid.UUID, db: DB, user: CurrentUser) -> list[Dataset]:
    """All datasets across the workspace's projects, newest first."""
    await require_workspace(db, workspace_id, user)
    return list(await db.scalars(select(Dataset).join(Project, Project.id == Dataset.project_id)
                                 .where(Project.workspace_id == workspace_id)
                                 .order_by(Dataset.updated_at.desc()).limit(500)))


@router.post("/projects/{project_id}/datasets", response_model=DatasetOut, status_code=201)
async def upload_dataset(
    project_id: uuid.UUID, db: DB, user: CurrentUser,
    file: Annotated[UploadFile, File()],
    name: Annotated[str | None, Form(max_length=200)] = None,
    description: Annotated[str, Form(max_length=5000)] = "",
) -> Dataset:
    project = await require_project(db, project_id, user)
    try:
        fmt = profiling.detect_format(file.filename or "")
    except profiling.UnsupportedFormat as exc:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, str(exc)) from None
    ds = Dataset(project_id=project.id, name=(name or Path(file.filename or "dataset").stem).strip(),
                 description=description, format=fmt, created_by=user.id)
    db.add(ds)
    await db.flush()
    try:
        await _store_version(db, project, ds, file, 1, user)
    except HTTPException:
        project_id, dataset_id = project.id, ds.id  # read before rollback expires them
        await db.rollback()
        storage.remove_dataset(project_id, dataset_id)
        raise
    await db.commit()
    await db.refresh(ds, ["versions"])
    return ds


@router.post("/datasets/{dataset_id}/versions", response_model=DatasetOut, status_code=201)
async def upload_version(dataset_id: uuid.UUID, db: DB, user: CurrentUser,
                         file: Annotated[UploadFile, File()]) -> Dataset:
    ds = await _get_dataset(db, dataset_id, user)
    try:
        fmt = profiling.detect_format(file.filename or "")
    except profiling.UnsupportedFormat as exc:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, str(exc)) from None
    if fmt != ds.format:
        raise HTTPException(status.HTTP_400_BAD_REQUEST,
                            f"New version must be {ds.format.value}, got {fmt.value}")
    project = await db.get(Project, ds.project_id)
    next_v = (await db.scalar(select(func.max(DatasetVersion.version))
                              .where(DatasetVersion.dataset_id == ds.id)) or 0) + 1
    await _store_version(db, project, ds, file, next_v, user)
    await db.commit()
    await db.refresh(ds, ["versions", "updated_at"])
    return ds


@router.get("/datasets/{dataset_id}", response_model=DatasetOut)
async def get_dataset(dataset_id: uuid.UUID, db: DB, user: CurrentUser) -> Dataset:
    return await _get_dataset(db, dataset_id, user)


@router.patch("/datasets/{dataset_id}", response_model=DatasetOut)
async def update_dataset(dataset_id: uuid.UUID, body: DatasetPatch, db: DB,
                         user: CurrentUser) -> Dataset:
    ds = await _get_dataset(db, dataset_id, user)
    for k, v in body.model_dump(exclude_unset=True).items():
        setattr(ds, k, v)
    await db.commit()
    await db.refresh(ds, ["versions"])
    return ds


@router.delete("/datasets/{dataset_id}", status_code=204)
async def delete_dataset(dataset_id: uuid.UUID, db: DB, user: CurrentUser) -> None:
    ds = await _get_dataset(db, dataset_id, user)
    project_id = ds.project_id
    await db.delete(ds)
    await db.commit()
    storage.remove_dataset(project_id, dataset_id)


@router.get("/datasets/{dataset_id}/preview", response_model=Preview)
async def preview_dataset(
    dataset_id: uuid.UUID, db: DB, user: CurrentUser,
    version: int | None = None,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=profiling.MAX_PREVIEW)] = 50,
) -> Preview:
    ds = await _get_dataset(db, dataset_id, user)
    v = _version(ds, version)
    cols, rows = await run_in_threadpool(profiling.preview, Path(v.storage_path), ds.format,
                                         offset, limit)
    return Preview(columns=cols, rows=rows, offset=offset, limit=limit, total=v.row_count)


@router.get("/datasets/{dataset_id}/image")
async def dataset_image(dataset_id: uuid.UUID, member: str, db: DB, user: CurrentUser,
                        version: int | None = None) -> Response:
    """Serve one image from an image-zip dataset, for previews."""
    ds = await _get_dataset(db, dataset_id, user)
    if ds.format != DatasetFormat.images:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Not an image dataset")
    if PurePosixPath(member).suffix.lower() not in profiling.IMAGE_EXT:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Not an image")
    v = _version(ds, version)

    def read() -> bytes:
        with zipfile.ZipFile(v.storage_path) as zf:
            info = zf.getinfo(member)  # KeyError if absent; no filesystem path is built
            if info.file_size > 25 * 1024 * 1024:
                raise ValueError("image too large to preview")
            return zf.read(info)

    try:
        data = await run_in_threadpool(read)
    except KeyError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Image not found") from None
    except ValueError as exc:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, str(exc)) from None
    media = mimetypes.guess_type(member)[0] or "application/octet-stream"
    return Response(data, media_type=media, headers={
        "Cache-Control": "private, max-age=3600", "X-Content-Type-Options": "nosniff"})


@router.get("/datasets/{dataset_id}/download")
async def download_dataset(dataset_id: uuid.UUID, db: DB, user: CurrentUser,
                           version: int | None = None) -> FileResponse:
    ds = await _get_dataset(db, dataset_id, user)
    v = _version(ds, version)
    return FileResponse(v.storage_path, filename=v.original_filename,
                        media_type="application/octet-stream")
