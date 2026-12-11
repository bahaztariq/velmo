"""Backups: one .tar.gz with a database dump, the uploaded data, models, artifacts and the server key.

The archive layout:
    manifest.json         what is inside and which version wrote it
    database.dump         pg_dump in custom format (restored with pg_restore --clean)
    secret_key            KERNIQ_SECRET_KEY, needed to open saved connection passwords and two-factor keys
    files/data/...        datasets, caches excluded
    files/models/...      downloaded and cached models
    files/artifacts/...   trained models and run outputs
"""

from __future__ import annotations

import json
import os
import shutil
import tarfile
import time
from datetime import UTC, datetime
from pathlib import Path

FILE_DIRS = ("data", "models", "artifacts")
# Never archived: the live database files (the dump covers them) and caches that rebuild themselves.
SKIP = {Path("data/postgres"), Path("data/redis"), Path("data/cache")}


def default_path(home: Path) -> Path:
    return home / "backups" / f"kerniq-backup-{datetime.now().strftime('%Y%m%d-%H%M%S')}.tar.gz"


def _skip(rel: Path) -> bool:
    return any(rel == s or s in rel.parents for s in SKIP)


def create(home: Path, dump: Path, secret_key: str, out: Path, version: str, with_files: bool = True) -> dict:
    """Write the archive. Returns the manifest."""
    out.parent.mkdir(parents=True, exist_ok=True)
    counts = {d: 0 for d in FILE_DIRS}
    manifest = {"format": 1, "kerniq": version, "created": datetime.now(UTC).isoformat(), "files": with_files, "counts": counts}
    tmp = out.with_suffix(out.suffix + ".partial")
    with tarfile.open(tmp, "w:gz") as tar:
        tar.add(dump, arcname="database.dump")
        _add_bytes(tar, "secret_key", secret_key.encode())
        if with_files:
            for d in FILE_DIRS:
                root = home / d
                if not root.exists():
                    continue
                for path in sorted(root.rglob("*")):
                    rel = path.relative_to(home)
                    if _skip(rel) or not (path.is_file() and not path.is_symlink()):
                        continue
                    tar.add(path, arcname=f"files/{rel.as_posix()}", recursive=False)
                    counts[d] += 1
        _add_bytes(tar, "manifest.json", json.dumps(manifest, indent=2).encode())
    os.chmod(tmp, 0o600)  # it holds the server key
    tmp.replace(out)
    return manifest


def _add_bytes(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    import io

    info = tarfile.TarInfo(name)
    info.size, info.mtime, info.mode = len(data), int(time.time()), 0o600
    tar.addfile(info, io.BytesIO(data))


def read_manifest(archive: Path) -> dict:
    with tarfile.open(archive, "r:gz") as tar:
        try:
            f = tar.extractfile("manifest.json")
        except KeyError:
            raise ValueError("This isn't a KERNIQ backup (no manifest.json)") from None
        return json.loads(f.read())


def extract(archive: Path, home: Path, work: Path) -> tuple[Path, str, Path | None]:
    """Unpack into place. Existing data, models and artifacts move to work/before-restore first.

    Returns (database dump path, secret key, folder holding the previous files or None).
    """
    work.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        for m in members:  # refuse anything that would land outside the target folders
            p = Path(m.name)
            if p.is_absolute() or ".." in p.parts or not (m.isfile() or m.isdir()):
                raise ValueError(f"Unsafe entry in the backup: {m.name}")
        tar.extract("database.dump", work, filter="data")
        key = tar.extractfile("secret_key").read().decode().strip()
        files = [m for m in members if m.name.startswith("files/")]
        moved = None
        if files:
            moved = work / "before-restore"
            for d in FILE_DIRS:
                src = home / d
                if not src.exists():
                    continue
                dest = moved / d
                dest.mkdir(parents=True, exist_ok=True)
                for child in src.iterdir():
                    if _skip(child.relative_to(home)):
                        continue  # the live database stays where it is; pg_restore replaces its contents
                    shutil.move(str(child), dest / child.name)
            for m in files:
                m = m.replace(name=m.name.removeprefix("files/"))
                tar.extract(m, home, filter="data")
    return work / "database.dump", key, moved
