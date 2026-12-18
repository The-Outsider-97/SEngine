"""Artifact identity is stable across revisions and independent of byte identity."""
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class ArtifactRef(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    artifact_id: UUID
    revision: Annotated[int, Field(ge=1)]
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
