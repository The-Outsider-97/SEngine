"""User-defined environments that the host sent to this session.

They are data: a scene, limits and rules. The same engine code as in the host runs them.
"""

from slai_engine.api.contracts.responses import EnvironmentState
from slai_engine.domain.contracts.authored import BYTES, Compiled
from slai_engine.simulation.authored import register
from slai_engine.utils.engine_errors import EngineError
from slai_engine.utils.engine_helpers import digest

QUOTA = 64


class Loaded:
    def __init__(self):
        self.held, self.pieces = {}, None

    def add(self, body):
        """Accept the pieces of one environment in order."""
        if body.key in self.held:
            return EnvironmentState(op=body.op, key=body.key, ready=True)
        if body.index == 0:
            self.pieces = (body.key, body.count, [])
        if self.pieces is None or self.pieces[:2] != (body.key, body.count) or len(self.pieces[2]) != body.index:
            self.pieces = None
            raise EngineError("conflict")
        parts = self.pieces[2]
        parts.append(body.text)
        if len(parts) < body.count:
            return EnvironmentState(op=body.op, key=body.key, ready=False)
        self.pieces = None
        data = "".join(parts).encode()
        if len(self.held) >= QUOTA:
            raise EngineError("conflict")
        if len(data) > BYTES or digest(data) != body.key:
            raise EngineError("asset")
        try:
            compiled = Compiled.model_validate_json(data)
        except ValueError as exc:
            raise EngineError("asset") from exc
        if compiled.key != body.key:  # another spelling of the same numbers
            raise EngineError("asset")
        self.held[body.key] = register(compiled)
        return EnvironmentState(op=body.op, key=body.key, ready=True)
