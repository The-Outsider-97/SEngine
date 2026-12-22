"""Serialized transfers share the session deadline, scope and cancellation."""

import os

from ..api.contracts.requests import Document
from ..integrations.slai.client import State
from ..utils.engine_errors import EngineError
from ..utils.engine_helpers import digest
from ..utils.host import read_at, write_at


def exchange(worker, body: Document, *, import_data=None, deadline_ns=None):
    if not worker.busy.acquire(False):
        raise EngineError("conflict")
    try:
        project = worker.project
        if worker.state != State.READY or worker.cancelled.is_set():
            raise EngineError("authority")
        if project.validate().revision != worker.scope.revision:
            raise EngineError("conflict")
        if import_data is not None:
            if body.op != "sgeo.inspect":
                raise EngineError("permission")
            data = import_data
        else:
            data = project.resolve(body.artifact)
        fd = worker.transfer
        os.ftruncate(fd, 0)
        if write_at(fd, data, 0) != len(data):
            raise EngineError("transport")
        from ..api.transport.client import remaining

        timeout = (
            worker.timeout
            if deadline_ns is None
            else min(worker.timeout, remaining(deadline_ns))
        )
        result = worker._exchange(body, timeout)
        size = result.source_size
        source = read_at(fd, size, 0)
        blob = read_at(fd, result.compiled_size, size)
        if (
            len(source) != size
            or len(blob) != result.compiled_size
            or digest(source) != result.info.sha256
            or digest(blob) != result.compiled_hash
            or body.op != "sgeo.edit"
            and data != source
        ):
            raise EngineError("asset")
        project.validate()
        return result, source, blob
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
        response, _, _ = exchange(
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
