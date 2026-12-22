"""Strict, closed local API. The generated JSON Schema is the wire contract."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field

from ...domain.contracts.asset import Hash
from ...domain.contracts.project import Handle
from ...settings import Contract

Coordinate = Annotated[float, Field(ge=-1e9, le=1e9)]
Point = tuple[Coordinate, Coordinate, Coordinate]


class Scope(Contract):
    project: UUID
    revision: int = Field(ge=1)
    run: UUID
    workspace: Literal["diagnostic"]


class Header(Contract):
    protocol: Literal[1]
    session: UUID
    seq: int = Field(ge=1, le=2**53 - 1)
    request: UUID
    scope: Scope
    deadline_ns: int = Field(gt=0)


class Hello(Contract):
    op: Literal["hello"]
    schema_hash: str = Field(pattern="^[0-9a-f]{64}$")
    commit: str = Field(pattern="^[0-9a-f]{40}$")
    version: str
    sgeo: str


class Distance(Contract):
    op: Literal["spatial.distance"]
    source: Point
    target: Point
    artifact: Handle | None = None


class Rollout(Contract):
    op: Literal["simulation.rollout"]
    world: int = Field(gt=0)
    run: int = Field(gt=0)
    revision: int = Field(gt=0)
    actions: tuple[Annotated[int, Field(ge=0, le=2)], ...] = Field(
        min_length=1, max_length=64
    )


class Batch(Contract):
    """Edit commands follow the documents in the transfer, outside the frame quota."""

    size: int = Field(gt=0, le=8 * 1024**2)
    sha256: Hash


class Document(Contract):
    op: Literal[
        "sgeo.inspect", "sgeo.compile", "sgeo.edit", "sgeo.evaluate", "sgeo.copy"
    ]
    artifact: Handle
    other: Handle | None = None
    batch: Batch | None = None
    time: float | None = Field(default=None, ge=0, le=1e6)
    name: str | None = Field(default=None, min_length=1, max_length=255)
    segments: int = Field(default=32, ge=8, le=128)


class Control(Contract):
    op: Literal["stop", "health", "learning.train", "document.write"]


class Request(Header):
    kind: Literal["request"]
    body: Annotated[
        Hello | Distance | Rollout | Document | Control, Field(discriminator="op")
    ]
