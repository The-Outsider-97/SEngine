"""Artifact identity is stable across revisions and independent of byte identity."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter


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
Extent = Annotated[float, Field(ge=0.002, le=2000)]
Matrix = Annotated[tuple[float, ...], Field(min_length=16, max_length=16)]


class Rename(Record):
    op: Literal["rename"]
    id: UUID
    value: str = Field(max_length=256)


class Transform(Record):
    op: Literal["transform"]
    id: UUID
    value: Matrix


Unit = Annotated[float, Field(ge=0, le=1)]
Colour = tuple[Unit, Unit, Unit]


class Body(Record):
    """Mass in kilograms. A body that is not dynamic only blocks others."""

    dynamic: bool = True
    mass: float = Field(default=1.0, ge=0.001, le=1e5)
    friction: float = Field(default=0.8, ge=0, le=10)
    restitution: float = Field(default=0.0, ge=0, le=1)


class Collider(Record):
    """Full extents and centre in metres, relative to the object. Unset fits the mesh."""

    type: Literal["none", "box", "sphere", "convex"]
    size: tuple[Extent, Extent, Extent] | None = None
    center: Vec | None = None


class Camera(Record):
    """Looks along local -Z with local +Y up. Vertical field of view in degrees."""

    fov: float = Field(default=45.0, ge=5, le=120)


class Light(Record):
    """Shines along local -Z. Intensity is lux for a sun and candela for a point."""

    kind: Literal["sun", "point"]
    colour: Colour = (1.0, 1.0, 1.0)
    intensity: float = Field(default=3.0, ge=0, le=1e5)


class Component(Record):
    body: Body | None = None
    collider: Collider | None = None
    camera: Camera | None = None
    light: Light | None = None


class Authoring(Record):
    """Another program keeps the editable source of this document inside it. The objects are only its view.

    `holds` names what that source has and the objects do not. `changed` says that the objects were
    edited here before SEngine protected them, so the program that owns the source will not show that.
    """

    app: Literal["SPADRA Modeller"]
    state: Literal["intact", "damaged", "unknown"]
    model: Hash | None
    revision: int | None
    unit: str
    holds: tuple[Annotated[str, Field(max_length=64)], ...] = Field(max_length=32)
    changed: bool


class Origin(Record):
    """The authored document that an independent copy was taken from. The copy lost what `source` holds."""

    document: UUID
    revision: int = Field(ge=1)
    sha256: Hash
    source: Authoring


class Source(Record):
    """Where an imported subtree came from. The worker adds `origin` when another program owns that source."""

    name: str = Field(min_length=1, max_length=255)
    sha256: Hash
    origin: Origin | None = None


class Material(Record):
    id: UUID
    name: str = Field(max_length=255)
    base_color: tuple[Unit, Unit, Unit, Unit]
    metallic: Unit
    roughness: Unit
    emissive: Colour
    textures: tuple[str, ...] = ()


class SetComponent(Record):
    op: Literal["component"]
    id: UUID
    value: Component | None


class Reparent(Record):
    """Keeps the world transform."""

    op: Literal["reparent"]
    id: UUID
    value: UUID | None


class Remove(Record):
    """Removes the subtree with its joints and animation tracks."""

    op: Literal["remove"]
    id: UUID


class Duplicate(Record):
    op: Literal["duplicate"]
    id: UUID


class Add(Record):
    """A new primitive in metres, centred on its own origin."""

    op: Literal["add"]
    id: UUID
    name: str = Field(max_length=255)
    parent: UUID | None = None
    shape: Literal["group", "box", "sphere", "cylinder"]
    size: tuple[Extent, Extent, Extent] = (1.0, 1.0, 1.0)
    transform: Matrix
    material: UUID | None = None
    component: Component | None = None


class Assign(Record):
    op: Literal["assign"]
    id: UUID
    value: UUID | None


class EditMaterial(Record):
    """Creates the material, or updates it and keeps its textures."""

    op: Literal["material"]
    value: Material


class Animate(Record):
    op: Literal["animate"]
    value: "Rig"


class Merge(Record):
    """Adds a copy of the second transferred document under one new group."""

    op: Literal["merge"]
    id: UUID
    name: str = Field(max_length=255)
    transform: Matrix
    source: Source


class Restore(Record):
    """Republishes the content of an earlier checkpoint as the next revision."""

    op: Literal["restore"]


class Detach(Record):
    """Makes the document independent of the program that owns its source. Comes first in its batch.

    The document keeps its identity, so everything that refers to it stays valid. Undo brings the source back.
    """

    op: Literal["detach"]


class ObjectInfo(Record):
    id: UUID
    parent: UUID | None
    name: str = Field(max_length=256)
    kind: str
    family: UUID | None
    material: UUID | None
    local: Matrix
    component: Component | None = None
    source: Source | None = None


class DocumentInfo(Record):
    document: UUID
    revision: int = Field(ge=1)
    sha256: Hash
    version: str
    requires: tuple[str, ...]
    unit: str
    bounds: tuple[Vec, Vec] | None
    objects: tuple[ObjectInfo, ...] = Field(max_length=256)
    materials: tuple[Material, ...]
    diagnostics: tuple[str, ...]
    animation: tuple[str, ...]
    exclusions: tuple[str, ...]
    name: str = ""
    rig: "Rig | None" = None
    authoring: Authoring | None = None
    origin: Origin | None = None


class Surface(Record):
    id: UUID
    world_si: Matrix
    frame: Matrix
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
    surfaces: tuple[Surface, ...] = Field(max_length=256)


# Rig records build on the vocabulary above, so they complete the unions last.
from .rig import Rig  # noqa: E402

Change = Annotated[
    Rename | Transform | SetComponent | Reparent | Remove | Duplicate | Add | Assign
    | EditMaterial | Animate | Merge | Restore | Detach,
    Field(discriminator="op"),
]
Changes = TypeAdapter(Annotated[tuple[Change, ...], Field(min_length=1, max_length=513)])  # 512 edits after a Detach
for model in (Animate, DocumentInfo):
    model.model_rebuild()
