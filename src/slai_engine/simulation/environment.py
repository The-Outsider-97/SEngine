"""Future native simulation port."""

from typing import Protocol
from uuid import UUID

from ..api.contracts.requests import Scope
from ..domain.contracts.project import Handle


class SimulationPort(Protocol):
    def step(
        self, scope: Scope, world: UUID, tick: int, actions: Handle, *, deadline_ns: int
    ) -> Handle:
        """Return the immutable observation for the resulting tick."""
        ...
