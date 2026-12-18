"""Artifact identity is stable across revisions and independent of byte identity."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class ArtifactRef(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    artifact_id: UUID
    revision: Annotated[int, Field(ge=1)]
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class Record(BaseModel):
    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", allow_inf_nan=False
    )


Hash = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Vec = tuple[float, float, float]
Matrix = Annotated[tuple[float, ...], Field(min_length=16, max_length=16)]


class Rename(Record):
    op: Literal["rename"]
    id: UUID
    value: str = Field(max_length=256)


class Transform(Record):
    op: Literal["transform"]
    id: UUID
    value: Matrix


class ObjectInfo(Record):
    id: UUID
    parent: UUID | None
    name: str = Field(max_length=256)
    kind: str
    family: UUID | None
    material: UUID | None
    local: Matrix


class DocumentInfo(Record):
    document: UUID
    revision: int = Field(ge=1)
    sha256: Hash
    version: str
    requires: tuple[str, ...]
    unit: str
    bounds: tuple[Vec, Vec] | None
    objects: tuple[ObjectInfo, ...] = Field(max_length=64)
    materials: tuple[UUID, ...]
    diagnostics: tuple[str, ...]
    animation: tuple[str, ...]
    exclusions: tuple[str, ...]


class Surface(Record):
    id: UUID
    world_si: Matrix
    vertices: int = Field(ge=0, le=500000)
    triangles: int = Field(ge=0, le=500000)
    uv: bool
    bounds: tuple[Vec, Vec] | None
    fidelity: Literal["group", "indexed", "planar-box", "tessellated"]
    collision: Literal["none", "aabb"]
    material_json: str = Field(max_length=16384)


class Texture(Record):
    id: UUID
    sha256: Hash
    size: int = Field(gt=0, le=16 * 1024**2)
    width: int = Field(gt=0, le=8192)
    height: int = Field(gt=0, le=8192)
    mime: Literal["image/png", "image/jpeg"]


class Index(Record):
    key: Hash
    textures: tuple[Texture, ...] = Field(max_length=64)
    surfaces: tuple[Surface, ...] = Field(max_length=64)
