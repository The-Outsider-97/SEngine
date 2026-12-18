"""Future caller-owned SLAI external learning service binding."""

from typing import Protocol
from uuid import UUID

from ..api.contracts.requests import Scope
from ..domain.contracts.project import Handle


class ExternalLearningPort(Protocol):
    def observe(
        self,
        scope: Scope,
        episode: UUID,
        tick: int,
        transition: Handle,
        *,
        schema_fingerprint: str,
        deadline_ns: int,
    ) -> Handle:
        """Return evidence of acceptance by a bound service."""
        ...
