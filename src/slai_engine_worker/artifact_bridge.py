"""Validate provenance of a bounded coordinate record without opening client paths."""

from slai_engine.utils.engine_errors import EngineError
from slai_engine.utils.engine_helpers import canonical_bytes, digest


def verify_points(msg, points):
    handle = msg.body.artifact
    if handle is None:
        return
    data = canonical_bytes(points)
    if (
        handle.project != msg.scope.project
        or handle.revision > msg.scope.revision
        or handle.size != len(data)
        or handle.reference.sha256 != digest(data)
    ):
        raise EngineError("permission")
