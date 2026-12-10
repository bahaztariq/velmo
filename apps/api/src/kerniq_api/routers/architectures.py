"""Saved networks from the visual builder."""

import uuid

from fastapi import APIRouter, HTTPException, status
from sqlalchemy import select

from kerniq_api import netspec
from kerniq_api.deps import DB, CurrentUser, require_project
from kerniq_api.models import Framework, ModelArchitecture, User
from kerniq_api.schemas import ArchitectureIn, ArchitectureOut

router = APIRouter(tags=["architectures"])


def _check(body: ArchitectureIn) -> None:
    if body.framework not in (Framework.pytorch, Framework.keras):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Networks are built for PyTorch or Keras")
    for i, layer in enumerate(body.graph.get("layers") or []):
        if not isinstance(layer, dict) or layer.get("type") not in netspec.LAYERS:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"Layer {i + 1}: unknown type")


async def _get(db, arch_id: uuid.UUID, user: User) -> ModelArchitecture:
    a = await db.get(ModelArchitecture, arch_id)
    if a is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Network not found")
    try:
        await require_project(db, a.project_id, user)
    except HTTPException:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Network not found") from None
    return a


@router.get("/projects/{project_id}/architectures", response_model=list[ArchitectureOut])
async def list_architectures(project_id: uuid.UUID, db: DB, user: CurrentUser) -> list[ModelArchitecture]:
    await require_project(db, project_id, user)
    return list(await db.scalars(select(ModelArchitecture).where(ModelArchitecture.project_id == project_id)
                                 .order_by(ModelArchitecture.updated_at.desc())))


@router.post("/projects/{project_id}/architectures", response_model=ArchitectureOut, status_code=201)
async def create_architecture(project_id: uuid.UUID, body: ArchitectureIn, db: DB, user: CurrentUser) -> ModelArchitecture:
    await require_project(db, project_id, user)
    _check(body)
    a = ModelArchitecture(project_id=project_id, created_by=user.id, **body.model_dump())
    db.add(a)
    await db.commit()
    await db.refresh(a)
    return a


@router.get("/architectures/{arch_id}", response_model=ArchitectureOut)
async def read_architecture(arch_id: uuid.UUID, db: DB, user: CurrentUser) -> ModelArchitecture:
    return await _get(db, arch_id, user)


@router.put("/architectures/{arch_id}", response_model=ArchitectureOut)
async def update_architecture(arch_id: uuid.UUID, body: ArchitectureIn, db: DB, user: CurrentUser) -> ModelArchitecture:
    a = await _get(db, arch_id, user)
    _check(body)
    for k, v in body.model_dump().items():
        setattr(a, k, v)
    await db.commit()
    await db.refresh(a)
    return a


@router.delete("/architectures/{arch_id}", status_code=204)
async def delete_architecture(arch_id: uuid.UUID, db: DB, user: CurrentUser) -> None:
    a = await _get(db, arch_id, user)
    await db.delete(a)
    await db.commit()
