"""Portable project and content-addressed asset records."""

from typing import Literal
from uuid import UUID

from pydantic import Field, model_validator

from ...settings import Contract
from .asset import ArtifactRef


class Handle(Contract):
    project: UUID
    revision: int = Field(ge=1)
    reference: ArtifactRef
    size: int = Field(ge=0, le=16 * 1024**2)
    producer: UUID


class Manifest(Contract):
    version: Literal[1]
    project: UUID
    revision: int = Field(ge=1)
    artifacts: tuple[Handle, ...] = Field(max_length=128)

    @model_validator(mode="after")
    def scope(self):
        identities = set()
        for h in self.artifacts:
            key = (h.reference.artifact_id, h.reference.revision)
            if (
                h.project != self.project
                or h.revision > self.revision
                or key in identities
            ):
                raise ValueError("invalid project reference")
            identities.add(key)
        if sum(h.size for h in self.artifacts) > 64 * 1024**2:
            raise ValueError("project quota")
        return self
