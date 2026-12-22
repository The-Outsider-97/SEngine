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

    body = msg.body
    handles = [h for h in (body.artifact, body.other) if h is not None]
    batch = body.batch
    if any(
        h.project != msg.scope.project or h.revision > msg.scope.revision
        for h in handles
    ) or os.fstat(fd).st_size != sum(h.size for h in handles) + (
        batch.size if batch else 0
    ):
        raise EngineError("permission")
    spans = [(h.size, h.reference.sha256) for h in handles]
    if batch:
        spans.append((batch.size, batch.sha256))
    parts, offset = [], 0
    for size, sha256 in spans:
        data = read_at(fd, size, offset)
        if len(data) != size or digest(data) != sha256:
            raise EngineError("asset")
        parts.append(data)
        offset += size
    return (
        parts[0],
        parts[1] if body.other is not None else None,
        parts[-1] if batch else None,
    )
