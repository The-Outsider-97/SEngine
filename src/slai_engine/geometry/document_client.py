"""Future document service port. No SGEO writer is registered."""

from typing import Protocol

from ..api.contracts.requests import Scope
from ..domain.contracts.project import Handle


class DocumentPort(Protocol):
    def validate(self, scope: Scope, document: Handle, *, deadline_ns: int) -> Handle:
        """Return a project-bound validation report."""
        ...
