"""Serialized transfers share the session deadline, scope and cancellation."""

import os
from dataclasses import dataclass

from ..api.contracts.requests import Batch, Document
from ..api.contracts.responses import DocumentResult
from ..domain.contracts.asset import Changes, DocumentInfo, Merge
from ..integrations.slai.client import State
from ..utils.engine_errors import EngineError
from ..utils.engine_helpers import digest
from ..utils.host import read_at, write_at


# Bytes from outside the project may be read or copied, but only a merge may
# bring them into an existing document.
IMPORTS = ("sgeo.inspect", "sgeo.compile", "sgeo.copy")


# SLAI checks every number of a document in Python, several times for one edit.
PATIENCE = 60  # further seconds for each MiB that is sent


@dataclass(frozen=True)
class Reply:
    result: DocumentResult
    info: DocumentInfo
    source: bytes
    payload: bytes


def exchange(
    worker, body: Document, *, changes=(), import_data=None, other_data=None, deadline_ns=None
):
    if not worker.busy.acquire(False):
        raise EngineError("conflict")
    try:
        project = worker.project
        if worker.state != State.READY or worker.cancelled.is_set():
            raise EngineError("authority")
        if project.validate().revision != worker.scope.revision:
            raise EngineError("conflict")
        if import_data is not None:
            if body.op not in IMPORTS:
                raise EngineError("permission")
            data = import_data
        else:
            data = project.resolve(body.artifact)
        parts = [data]
        if other_data is not None:
            if not any(isinstance(c, Merge) for c in changes):
                raise EngineError("permission")
            parts.append(other_data)
        elif body.other is not None:
            parts.append(project.resolve(body.other))
        if changes:
            raw = Changes.dump_json(tuple(changes), exclude_none=False)
            if len(raw) > 8 << 20:
                raise EngineError("capability")
            body = body.model_copy(
                update={"batch": Batch(size=len(raw), sha256=digest(raw))}
            )
            parts.append(raw)
        fd = worker.transfer
        os.ftruncate(fd, 0)
        offset = 0
        for part in parts:
            if write_at(fd, part, offset) != len(part):
                raise EngineError("transport")
            offset += len(part)
        from ..api.transport.client import remaining

        timeout = worker.timeout + PATIENCE * offset / (1 << 20)
        if deadline_ns is not None:
            timeout = min(timeout, remaining(deadline_ns))
        result = worker._exchange(body, timeout)
        size = result.source_size
        source = read_at(fd, size, 0)
        raw = read_at(fd, result.info_size, size)
        blob = read_at(fd, result.compiled_size, size + result.info_size)
        if (
            len(source) != size
            or len(raw) != result.info_size
            or len(blob) != result.compiled_size
            or digest(source) != result.source_hash
            or digest(raw) != result.info_hash
            or digest(blob) != result.compiled_hash
            or body.op not in ("sgeo.edit", "sgeo.copy")
            and data != source
        ):
            raise EngineError("asset")
        info = DocumentInfo.model_validate_json(raw)
        if info.sha256 != result.source_hash:
            raise EngineError("asset")
        project.validate()
        return Reply(result, info, source, blob)
    except BaseException as exc:
        if not isinstance(exc, EngineError) or exc.code not in (
            "permission",
            "asset",
            "capability",
            "conflict",
        ):
            worker._dispose()
            worker.state = State.FAILED
        raise
    finally:
        worker.busy.release()


class DocumentPort:
    """Scoped validation for callers holding a live authenticated session."""

    def __init__(self, worker):
        self.worker = worker

    def validate(self, scope, document, *, deadline_ns):
        if self.worker.state != State.READY or self.worker.scope != scope:
            raise EngineError("permission")
        response = exchange(
            self.worker,
            Document(op="sgeo.inspect", artifact=document),
            deadline_ns=deadline_ns,
        )
        if (response.info.document, response.info.revision) != (
            document.reference.artifact_id,
            document.reference.revision,
        ):
            raise EngineError("conflict")
        return document
