"""Host-side document session. No caller path is sent to SLAI."""

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from uuid import UUID, uuid4

from ...assets.catalog import register
from ...commands.dispatcher import authorize, commit, restore
from ...commands.transactions import History, Journal
from ...domain.contracts.asset import ArtifactRef
from ...domain.contracts.project import Handle
from ...geometry.document_client import exchange
from ...projects.persistence import head, publish, save_as
from ...projects.records import Records
from ...utils.engine_errors import EngineError
from ...utils.engine_helpers import digest, project_path, regular_input
from ..contracts.requests import Document

log = logging.getLogger("sengine.documents")


class Documents:
    def __init__(self, worker):
        self.worker = worker
        self.project = worker.project
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.guard = Lock()
        self.pending = None
        self.closed = False
        self.histories, self.shown, self.edited = {}, None, None
        self.latest = (None, None)
        self.journals = Records(self.project.root, "history", Journal)

    @property
    def history(self):
        """Undo and redo of the shown document. Without a window, of the one edited last."""
        return self.history_of(self.shown or self.edited)

    def history_of(self, document):
        """Undo and redo of one document. They continue where the last session ended."""
        if document not in self.histories:
            self.histories[document] = self._resumed(document)
        return self.histories[document]

    def _resumed(self, document):
        if document is None or document.hex not in self.journals.names():
            return History()
        artifacts = self.project.manifest.artifacts
        try:
            return History.resume(self.journals.load(document.hex), artifacts, head(self.project.manifest, document))
        except EngineError as exc:
            log.warning("the undo history of a document cannot be used: %s", exc)
            return History()

    def _keep(self, document):
        """The edit itself is already safe. Without its journal only a later session loses the undo steps."""
        try:
            self.journals.save(document.hex, self.histories[document].journal(document))
        except (EngineError, OSError) as exc:
            log.warning("the undo history was not saved: %s", exc)

    def show(self, document):
        """The operator looks at this document. Queued edits of another one do not change that."""
        self.shown = document

    def _start(self):
        if self.closed:
            raise EngineError("conflict")
        manifest = self.project.validate()
        self.worker.start()
        return manifest

    def replace(self, worker):
        """Continue with another process of the same project. Refused once the session has closed."""
        with self.guard:
            if self.closed or worker.project is not self.project:
                raise EngineError("cancel")
            self.worker = worker

    def inspect_file(self, relative, *, adopt=False):
        if adopt and not self.worker.edit_documents:
            raise EngineError("permission")
        data = self.read(project_path(self.project.root, relative, file=True))
        info = self.inspect_bytes(data)
        if not adopt:
            return info
        return publish(self.project, None, info, data)

    @staticmethod
    def read(path):
        """Bytes of one SGEO file chosen by the operator, inside the project or not."""
        if path.suffix.lower() != ".sgeo":
            raise EngineError("asset")
        with regular_input(path, limit=16 << 20) as (stream, stat):
            if stat.st_nlink != 1:
                raise EngineError("permission")
            return stream.read((16 << 20) + 1)

    def _stage(self, data, info=None):
        """Address bytes that the project does not hold, for this session only."""
        m = self._start()
        return Handle(
            project=m.project,
            revision=m.revision,
            producer=self.project.run,
            size=len(data),
            reference=ArtifactRef(
                artifact_id=info.document if info else uuid4(),
                revision=info.revision if info else 1,
                sha256=digest(data),
            ),
        )

    def inspect_bytes(self, data):
        return exchange(
            self.worker,
            Document(op="sgeo.inspect", artifact=self._stage(data)),
            import_data=data,
        ).info

    def preview(self, data, segments=16):
        """Compile a file without adopting it, for thumbnails and drag previews."""
        info = self.inspect_bytes(data)
        reply = exchange(
            self.worker,
            Document(op="sgeo.compile", artifact=self._stage(data, info), segments=segments),
            import_data=data,
        )
        return register(reply.info, reply.payload, segments, self.worker.hello.commit)

    def copy(self, data, name, *, approved=False):
        """Adopt a copy with its own identity, at revision one."""
        authorize(self.worker, approved)
        reply = exchange(
            self.worker,
            Document(op="sgeo.copy", artifact=self._stage(data), name=name),
            import_data=data,
        )
        return publish(self.project, None, reply.info, reply.source)

    def evaluate(self, handle, time):
        """SLAI's own animated pose, in document units, keyed by object."""
        self._start()
        reply = exchange(
            self.worker, Document(op="sgeo.evaluate", artifact=handle, time=float(time))
        )
        return {
            UUID(oid): (tuple(pose["world"]), pose["visible"])
            for oid, pose in json.loads(reply.payload).items()
        }

    def inspect(self, handle):
        self._start()
        return exchange(self.worker, Document(op="sgeo.inspect", artifact=handle)).info

    def save(self, handle, relative, *, expected=None, approved=False):
        authorize(self.worker, approved)
        info = self.inspect(handle)
        if (info.document, info.revision) != (
            handle.reference.artifact_id,
            handle.reference.revision,
        ):
            raise EngineError("conflict")
        path = project_path(self.project.root, relative, file=True)
        if info.origin is not None and path.is_file() and self.inspect_bytes(self.read(path)).authoring:
            # An independent copy never replaces the only file with the editable model.
            raise EngineError("conflict", reason="authored_file")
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
        reply = exchange(
            self.worker, Document(op="sgeo.compile", artifact=handle, segments=segments)
        )
        check()
        asset = register(reply.info, reply.payload, segments, self.worker.hello.commit)
        check()
        if self.project.validate() != m or self.worker.cancelled.is_set():
            raise EngineError("conflict")
        return asset, reply.result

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

    def _committed(self, result):
        self.latest = result
        self.edited = result[0].reference.artifact_id
        self.history_of(self.edited).prune(self.project.manifest.artifacts)
        self._keep(self.edited)
        return result[0]

    def edit(self, handle, changes, *, approved=False, merge=None):
        """One batch, one revision, one undo step. `merge` holds the bytes to import."""
        authorize(self.worker, approved)
        self._start()
        other = self._stage(merge) if merge is not None else None
        history = self.history_of(handle.reference.artifact_id)
        result = commit(
            self.worker, handle, tuple(changes), approved, other=other, other_data=merge
        )
        history.record(handle, result[0])
        return self._committed(result)

    def _restore(self, stack, approved, document):
        self._start()
        history = self.history_of(document or self.shown or self.edited)
        steps = getattr(history, stack)
        current, target = history.next(steps)
        result = restore(self.worker, current, target, approved)
        history.moved(steps, result[0])
        return self._committed(result)

    def undo(self, *, approved=False, document=None):
        return self._restore("undo", approved, document)

    def redo(self, *, approved=False, document=None):
        return self._restore("redo", approved, document)

    def close(self):
        """End the session and its process. Safe to repeat."""
        with self.guard:
            self.closed = True
        self.cancel()
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.worker.stop()
