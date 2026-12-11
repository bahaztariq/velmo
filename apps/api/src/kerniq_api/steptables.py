"""Join steps name another dataset by id. The API checks that the dataset is in the same project and
fills in where its file is; values the client sends under keys starting with "_" are always dropped,
so a step can never point a worker at an arbitrary path."""

import uuid

from fastapi import HTTPException, status

from kerniq_api.models import Dataset
from kerniq_api.profiling import TABULAR


def clean(steps: list[dict]) -> list[dict]:
    return [{**s, "params": {k: v for k, v in (s.get("params") or {}).items() if not str(k).startswith("_")}}
            if isinstance(s, dict) else s for s in steps or []]


async def resolve(db, project_id: uuid.UUID, steps: list[dict]) -> list[dict]:
    from kerniq_api.routers.datasets import _version

    out = clean(steps)
    for s in out:
        if not isinstance(s, dict) or s.get("type") != "join":
            continue
        p = s["params"]
        try:
            ds_id = uuid.UUID(str(p.get("dataset") or ""))
        except ValueError:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Choose the dataset to join") from None
        ds = await db.get(Dataset, ds_id)
        if ds is None or ds.project_id != project_id:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "The dataset to join isn't in this project")
        if ds.format not in TABULAR:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Only tables can be joined")
        if not (p.get("left_on") or "").strip():
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Name the key column to join on")
        v = _version(ds, None)
        p["_path"], p["_format"], p["_version"], p["_name"] = v.storage_path, ds.format.value, v.version, ds.name
    return out
