"""Dataset files on disk under $KERNIQ_DATA_DIR/data/projects/<project>/datasets/."""

import hashlib
import re
import shutil
import uuid
from pathlib import Path

from fastapi import UploadFile

from kerniq_api.config import get_settings

CHUNK = 1024 * 1024


class UploadTooLarge(Exception):
    pass


def projects_root() -> Path:
    return get_settings().data_dir / "data" / "projects"


def safe_name(filename: str) -> str:
    """Keep only a harmless basename: no paths, no hidden files, limited charset."""
    name = Path(filename.replace("\\", "/")).name
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).lstrip(".") or "upload"
    return name[:200]


def version_path(project_id: uuid.UUID, dataset_id: uuid.UUID, version: int, filename: str) -> Path:
    return projects_root() / str(project_id) / "datasets" / str(dataset_id) / f"v{version}" / safe_name(filename)


async def save_upload(upload: UploadFile, dest: Path) -> tuple[int, str]:
    """Stream an upload to disk in chunks. Returns (size, sha256). Never holds the file in memory."""
    limit = int(get_settings().max_upload_gb * 1024**3)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    digest, size = hashlib.sha256(), 0
    try:
        with tmp.open("wb") as f:
            while chunk := await upload.read(CHUNK):
                size += len(chunk)
                if size > limit:
                    raise UploadTooLarge
                digest.update(chunk)
                f.write(chunk)
        tmp.replace(dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return size, digest.hexdigest()


def remove_dataset(project_id: uuid.UUID, dataset_id: uuid.UUID) -> None:
    shutil.rmtree(projects_root() / str(project_id) / "datasets" / str(dataset_id), ignore_errors=True)


def remove_project(project_id: uuid.UUID) -> None:
    shutil.rmtree(projects_root() / str(project_id), ignore_errors=True)
