"""Host-side document session. No caller path is sent to SLAI."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from uuid import uuid4

from ...assets.catalog import register
from ...commands.dispatcher import commit
from ...domain.contracts.asset import ArtifactRef
from ...domain.contracts.project import Handle
from ...geometry.document_client import exchange
from ...projects.persistence import head, publish, save_as
from ...utils.engine_errors import EngineError
from ...utils.engine_helpers import digest, project_path, regular_input
from ..contracts.requests import Document


class Documents:
    def __init__(self, worker):
        self.worker = worker
        self.project = worker.project
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.guard = Lock()
        self.pending = None
        self.closed = False
        self.undo_stack = []
        self.redo_stack = []

    def _start(self):
        if self.closed:
            raise EngineError("conflict")
        manifest = self.project.validate()
        if self.worker.process and self.worker.scope.revision != manifest.revision:
            self.worker.stop()
        self.worker.start()
        return manifest

    def inspect_file(self, relative, *, adopt=False):
        if adopt and not self.worker.edit_documents:
            raise EngineError("permission")
        path = project_path(self.project.root, relative, file=True)
        if path.suffix.lower() != ".sgeo":
            raise EngineError("asset")
        with regular_input(path, limit=16 << 20) as (stream, stat):
            if stat.st_nlink != 1:
                raise EngineError("permission")
            data = stream.read((16 << 20) + 1)
        m = self._start()
        stage = Handle(
            project=m.project,
            revision=m.revision,
            producer=self.project.run,
            size=len(data),
            reference=ArtifactRef(artifact_id=uuid4(), revision=1, sha256=digest(data)),
        )
        reply, _, _ = exchange(
            self.worker, Document(op="sgeo.inspect", artifact=stage), import_data=data
        )
        if not adopt:
            return reply.info
        return publish(self.project, None, reply.info, data)

    def inspect(self, handle):
        self._start()
        return exchange(self.worker, Document(op="sgeo.inspect", artifact=handle))[
            0
        ].info

    def save(self, handle, relative, *, expected=None, approved=False):
        if not self.worker.edit_documents or approved is not True:
            raise EngineError("permission")
        info = self.inspect(handle)
        if (info.document, info.revision) != (
            handle.reference.artifact_id,
            handle.reference.revision,
        ):
            raise EngineError("conflict")
        return save_as(self.project, handle, relative, expected)

    def compile(self, handle, segments=32, *, _cancel=None):
        def check():
            if _cancel is not None and _cancel.is_set():
                raise EngineError("cancel")

        check()
        m = self._start()
        check()
        if head(m, handle.reference.artifact_id) != handle:
            raise EngineError("conflict")
        reply, _, blob = exchange(
            self.worker, Document(op="sgeo.compile", artifact=handle, segments=segments)
        )
        check()
        asset = register(reply.info, blob, segments, self.worker.hello.commit)
        check()
        if self.project.validate() != m or self.worker.cancelled.is_set():
            raise EngineError("conflict")
        return asset, reply

    def submit(self, handle, segments=32):
        with self.guard:
            if self.pending and not self.pending.done():
                raise EngineError("conflict")
            self.signal = Event()
            self.pending = self.pool.submit(
                self.compile, handle, segments, _cancel=self.signal
            )
            return self.pending

    def cancel(self):
        with self.guard:
            if self.pending and not self.pending.done() and not self.pending.cancel():
                self.signal.set()
                self.worker.cancel()

    def edit(self, handle, changes, *, approved=False):
        self._start()
        updated, undo = commit(self.worker, handle, tuple(changes), approved)
        self.undo_stack.append((updated, undo))
        self.redo_stack.clear()
        return updated

    def _restore(self, src, dst, approved):
        if not src:
            raise EngineError("conflict")
        self._start()
        handle, changes = src[-1]
        updated, inverse = commit(self.worker, handle, changes, approved)
        src.pop()
        for i in reversed(range(len(src))):
            if src[i][0].reference.artifact_id == updated.reference.artifact_id:
                src[i] = (updated, src[i][1])
                break
        dst.append((updated, inverse))
        return updated

    def undo(self, *, approved=False):
        return self._restore(self.undo_stack, self.redo_stack, approved)

    def redo(self, *, approved=False):
        return self._restore(self.redo_stack, self.undo_stack, approved)

    def close(self):
        self.closed = True
        self.cancel()
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.worker.stop()
