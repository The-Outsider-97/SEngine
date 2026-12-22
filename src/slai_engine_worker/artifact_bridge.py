"""Validate provenance of a bounded coordinate record without opening client paths."""

from slai_engine.utils.engine_errors import EngineError
from slai_engine.utils.engine_helpers import canonical_bytes, digest
from slai_engine.utils.host import read_at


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


def source_bytes(msg, fd):
    import os

    h = msg.body.artifact
    if (
        h.project != msg.scope.project
        or h.revision > msg.scope.revision
        or os.fstat(fd).st_size != h.size
    ):
        raise EngineError("permission")
    data = read_at(fd, h.size, 0)
    if len(data) != h.size or digest(data) != h.reference.sha256:
        raise EngineError("asset")
    return data
