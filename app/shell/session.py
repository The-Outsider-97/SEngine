"""Editor application state. Widgets observe signals and call these methods only.

Blocking work runs on one background thread, so document operations stay ordered. The
native worlds used for playback stay on the interface thread that owns them.
"""

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer, Signal

from ... import bootstrap
from ..._native import NativeError
from ...api.contracts.requests import Distance
from ...api.endpoints.documents import Documents
from ...commands.dispatcher import authorize
from ...domain.contracts.asset import (
    Animate, Assign, Detach, EditMaterial, Merge, Remove, Rename, Reparent, SetComponent, Source, Transform,
)
from ...domain.contracts.rig import Rig
from ...domain.contracts.simulation import RunSettings
from ...domain.contracts.world import metres
from ...geometry.clearance import clearance
from ...integrations.slai.client import State
from ...projects.persistence import head
from ...projects.project_manager import Project
from ...rigging import kinematics
from ...rigging.animation import Player, clip_of
from ...rigging.rig_editor import pose_joint
from ...settings import load_settings
from ...simulation.acting import resolved
from ...simulation.live import LiveRun
from ...utils.engine_errors import EngineError, classify
from ...utils.engine_helpers import atomic_write, digest, project_path
from .studio import Studio

log = logging.getLogger("sengine.editor")


HOLD_SECONDS = 1.0  # how long a pause may hold the window when a physics step is slow
QUEUE = 64  # waiting operations. More would hide what the operator is really doing


@dataclass
class Job:
    """One operation and the project and document it was asked for."""

    label: str
    work: object
    done: object = None
    failed: object = None
    quiet: bool = False
    scope: object = None
    sheet: object = None
    result: object = None
    error: object = None


@dataclass(frozen=True)
class Connection:
    """Trusted deployment inputs chosen by the operator, never by a project."""

    root: Path | None = None
    python: Path | None = None
    key: Path | None = None
    state: Path | None = None

    def missing(self):
        """Why the worker cannot start, or None."""
        if not self.root or not self.root.is_dir():
            return "Choose the pinned SLAI checkout."
        if not self.python or not self.python.is_file():
            return "Choose the Python of the worker environment."
        if not self.key or not self.key.is_file():
            return "Choose or create a Governance key."
        return None


class Session(QObject):
    opened = Signal()  # project opened or closed
    changed = Signal()  # document content
    posed = Signal()  # displayed matrices
    selected = Signal()
    jobs = Signal()
    connection = Signal()  # worker state
    history = Signal()
    playback = Signal()  # run or clip transport
    prepared = Signal()  # a new run shows its first tick
    noticed = Signal(str, str)  # level, text
    files = Signal()
    _finished = Signal(object)
    _built = Signal(object, object)  # a run that is ready, or the reason why it is not

    def __init__(self, prefs, connection=Connection(), options=None):
        super().__init__()
        self.prefs, self.link = prefs, connection
        self.options = options or {}
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sengine-editor")
        self._finished.connect(self._deliver, Qt.ConnectionType.QueuedConnection)
        self._built.connect(self._run_ready, Qt.ConnectionType.QueuedConnection)
        self.consent = lambda info: False  # the window asks the operator
        self.building = self._then = None  # a run in preparation and what to do with it
        self.queue = []
        self.project = self.documents = None
        self.scope = object()  # replaced whenever a project opens or closes
        self.epoch = self.line_ = 0
        self.run_settings = RunSettings(scenario="auto")
        self._clear()
        self.clock = QTimer(self)
        self.clock.setTimerType(Qt.TimerType.PreciseTimer)
        self.clock.setInterval(8)
        self.clock.timeout.connect(self._tick)
        self.watch = QTimer(self)
        self.watch.setInterval(1000)
        self.watch.timeout.connect(self._watch)
        self.watch.start()
        self._last_state = None
        self.studio = Studio(self)

    @property
    def worker(self):
        """The document worker of the open project. It never outlives its project here."""
        return self.documents.worker if self.documents else None

    def _clear(self):
        self.sheet = object()  # replaced whenever another document is shown
        self.handle = self.info = self.asset = self.path = self.saved = None
        self.pending = 0
        self.assets = {}
        self.selection = ()
        self.hidden = frozenset()
        self.overrides = {}
        self.joints = {}
        self.clip_id = None
        self.time = 0.0
        self.playing = None  # None, "clip" or "run"
        self.loop = True
        self.run = None
        self.trouble = None  # why the last run could not start or stopped
        self.run_tick = 0
        self.workspace = getattr(self, "workspace", "scene")
        self._posing = self._good = None
        self.pace, self._pacing, self._lead = None, [0.0, 0.0], 0

    # ---- Background work ----

    def submit(self, label, work, done=None, failed=None, quiet=False, stale=None, sheet=False, cleanup=False):
        """Run `work` behind everything that was asked for before.

        `work` must hold the objects it needs. It may not look them up here, because the operator
        can open another project meanwhile. `done` and `failed` are left out when that happened,
        and with `sheet` also when another document is shown. `cleanup` runs whatever happens.
        """
        if len(self.queue) >= QUEUE and not cleanup:
            self.noticed.emit("warning", f"{label}: wait until the queued operations have finished.")
            return None
        job = Job(label, work, done, failed, quiet, self.scope, self.sheet if sheet else None)
        self.queue.append(job)
        epoch = self.epoch

        def execute():
            try:
                if not cleanup and (epoch != self.epoch or stale is not None and stale()):
                    raise EngineError("cancel")
                job.result = work()
            except BaseException as exc:  # delivered to the interface, never dropped
                job.error = classify(exc)
            self._finished.emit(job)

        self.pool.submit(execute)
        self.jobs.emit()
        return job

    def _deliver(self, job):
        if job in self.queue:
            self.queue.remove(job)
        if job.scope is not self.scope or job.sheet is not None and job.sheet is not self.sheet:
            if job.error is None or job.error.code != "cancel":
                log.info("%s: its project or document is no longer shown. %s", job.label, job.error or "")
        elif job.error is not None:
            level = "info" if job.error.code == "cancel" else "error"
            text = f"{job.label}: {job.error}"
            log.log(logging.INFO if level == "info" else logging.ERROR, "%s", text)
            if job.failed:
                job.failed(job.error)
            if not job.quiet:
                self.noticed.emit(level, text)
        elif job.done:
            job.done(job.result)
        self.jobs.emit()
        self.connection.emit()

    @property
    def job(self):
        """The visible operation in progress."""
        return next((j for j in self.queue if not j.quiet), None)

    def cancel(self):
        """Stop the current operation. The worker session ends and a new one starts on demand."""
        if not self.queue:
            return
        self.epoch += 1
        if self.worker:
            self.worker.cancel()
            self.submit("Restart SLAI worker", self._renewal(), quiet=True)

    def _watch(self):
        state = self.worker_state()
        if state != self._last_state:
            self._last_state = state
            self.connection.emit()

    # ---- Worker ----

    def worker_state(self):
        """(level, text) for the status bar. Reports only observed state."""
        if self.link.missing():
            return "off", "not configured"
        if self.worker is None:
            return "off", "not started"
        process = self.worker.process
        if self.worker.state == State.READY and process and process.poll() is None:
            return "on", "Spatial"
        if self.worker.state == State.READY:
            return "error", "stopped unexpectedly"
        return {
            State.STARTING: ("busy", "starting"),
            State.STOPPING: ("busy", "stopping"),
            State.DEGRADED: ("error", "Spatial unavailable"),
            State.FAILED: ("error", "failed"),
        }.get(self.worker.state, ("off", "not started"))

    def _make_worker(self, project):
        settings = load_settings(project=project.root, **self.options)
        link = self.link
        return bootstrap.make_worker(
            project, settings, link.root, link.python, link.state, link.key, edit_documents=True
        )

    def _renewal(self):
        """Work that replaces the worker after a failure or cancel. Undo history stays."""
        project, documents = self.project, self.documents

        def work():
            worker = self._make_worker(project)
            try:
                documents.worker.stop()
            except EngineError as exc:
                log.warning("previous worker: %s", exc)
            documents.replace(worker)
            worker.start()

        return work

    def restart_worker(self):
        if self.project:
            self.submit("Restart SLAI worker", self._renewal(),
                        lambda _: self.noticed.emit("info", "SLAI worker is ready."))

    def configure(self, link):
        self.link = link
        self.connection.emit()
        self.studio.changed.emit()
        if self.project and not link.missing():
            self.submit("Start SLAI worker", self._renewal(), lambda _: self._resume_document())

    def unconnected(self):
        """Say what is missing when SLAI cannot start. Every document goes through it."""
        missing = self.link.missing()
        if missing:
            self.noticed.emit("error", f"SGEO files open through SLAI, which is not connected yet. {missing} "
                              "See Project > SLAI connection.")
        return bool(missing)

    def _resume_document(self):
        if self.asset is None and not self.queue and self.prefs_document():
            self.open_document(self.prefs_document())

    # ---- Project ----

    def create_project(self, root, template):
        """`template` maps project-relative names to bytes. The first one opens."""

        def work():
            project = Project.create(root)
            try:
                for name, data in template.items():
                    target = project_path(project.root, name)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    atomic_write(target, data)
            finally:
                project.close()

        (first, *_) = template
        self.submit("Create project", work, lambda _: self.open_project(root, first))

    def open_project(self, root, document=None):
        self.close_project()
        root = Path(root)
        project = None
        try:
            project = Project(root)
            project.validate()
            documents = Documents(self._make_worker(project))
        except (EngineError, OSError) as exc:
            if project is not None:
                project.close()
            self.noticed.emit("error", f"Open project: {classify(exc)}")
            return False
        self.scope = object()
        self.project, self.documents = project, documents
        # An edit of the project that just closed may still be publishing. This runs behind it.
        self.submit("Read project", project.refresh, quiet=True, cleanup=True)
        self.prefs.remember(self.project.root)
        log.info("opened project %s", self.project.root)
        self.run_settings = self.prefs.run_settings(self.project.manifest.project)
        self.studio.open(self.project)
        self.opened.emit()
        self.files.emit()
        if self.link.missing():
            self.noticed.emit("warning", f"SLAI worker is not configured. {self.link.missing()}")
            return True
        self.submit("Start SLAI worker", self.documents._start)
        document = document or self.prefs_document()
        if document:
            self.open_document(document)
        return True

    def prefs_document(self):
        name = self.prefs.document(self.project.manifest.project)
        if name and (self.project.root / name).is_file():
            return name
        scenes = self.sgeo_files()
        return scenes[0] if len(scenes) == 1 else None

    def close_project(self):
        if self.project is None:
            return
        self.stop()
        self.epoch += 1
        documents, project, end_jobs = self.documents, self.project, self.studio.release()
        documents.closed = True  # nothing that still waits may start another process
        if self.queue:
            documents.worker.cancel()
        self.project = self.documents = None
        self.scope = object()
        self._clear()

        def work():
            try:
                end_jobs()
            finally:
                try:
                    documents.close()
                finally:
                    project.close()

        self.submit("Close project", work, quiet=True, cleanup=True)
        self.opened.emit()
        self.changed.emit()
        self.history.emit()

    def shutdown(self):
        """Close everything and wait for the worker process to exit."""
        self.watch.stop()
        self.close_project()
        self.pool.shutdown(wait=True)
        self.studio.shutdown()

    def sgeo_files(self):
        if self.project is None:
            return []
        root = self.project.root
        return sorted(
            p.relative_to(root).as_posix()
            for p in root.rglob("*.sgeo")
            if p.is_file() and p.relative_to(root).parts[0] != "objects"
        )

    # ---- Document ----

    @property
    def dirty(self):
        return self.info is not None and (self.pending > 0 or self.saved != self.info.sha256)

    @property
    def editable(self):
        return self.asset is not None and self.playing != "run" and self.documents is not None

    def _open(self, project, documents, path, trust=True):
        """Prefer the newest checkpoint of the same document over the file."""
        data = documents.read(project_path(project.root, path, file=True))
        info = documents.inspect_bytes(data)
        latest = head(project.validate(), info.document)
        recovered = False
        if latest is None:
            latest = documents.inspect_file(path, adopt=True)
        elif latest.reference.sha256 != info.sha256:
            known = {h.reference.sha256 for h in project.manifest.artifacts}
            if trust and info.sha256 not in known and info.sha256 != self.prefs.saved(info.document):
                raise EngineError("conflict", reason="file_diverged")
            recovered = True
        asset, _ = documents.compile(latest)
        return path, latest, asset, info.sha256, recovered

    def open_document(self, path, trust=True):
        if self.unconnected():
            return
        self.stop()
        project, documents = self.project, self.documents

        def done(result):
            path, handle, asset, saved, recovered = result
            self._clear()
            self.path, self.handle, self.asset, self.saved = path, handle, asset, saved
            self.info = asset.info
            documents.show(asset.info.document)
            self._remember(asset)
            self.clip_id = asset.info.rig.active if asset.info.rig else None
            self.prefs.set_document(self.project.manifest.project, path)
            self.changed.emit()
            self.selected.emit()
            self.history.emit()
            self.playback.emit()
            log.info("opened %s at revision %d", path, asset.info.revision)
            if recovered:
                self.noticed.emit("warning", "Recovered edits that were not saved to the file.")
            owner = asset.info.authoring
            if owner is None:
                return
            if owner.state == "damaged":
                self.noticed.emit("warning", f"The editable {owner.app} model in this file is damaged. "
                                             "SEngine shows the shapes stored next to it and leaves the file as it is.")
            elif owner.changed:
                self.noticed.emit("warning", f"{owner.app} owns this model and will not show the edits that were made here. "
                                             "The next edit offers an independent version that keeps them.")
            else:
                self.noticed.emit("info", f"{owner.app} owns this model. Only that program can change: {held(owner)}.")

        def failed(error):
            if error.reason == "file_diverged":
                self.diverged.emit(path)

        self.submit(f"Open {path}", lambda: self._open(project, documents, path, trust), done, failed)

    diverged = Signal(str)
    guarded = Signal(str)  # the file at this path holds the only editable model, so it is not replaced

    def open_copy(self, source, name, path):
        """Open bytes as a new document with its own identity, stored at `path`."""
        if self.unconnected():
            return
        documents = self.documents

        def work():
            handle = documents.copy(source, name, approved=True)
            sha = documents.save(handle, path, approved=True)
            return path, sha, documents.compile(handle)[0].info.origin

        def done(result):
            self.files.emit()
            self.open_document(result[0])
            if result[2] is not None and result[2].document != self._copied:
                self._copied = result[2].document
                self.noticed.emit("info", f"Opened an independent copy. Only the original has: {held(result[2].source)}.")

        self.submit(f"Create {path}", work, done)

    _copied = None  # said once for each original

    def _remember(self, asset):
        self.assets.pop(asset.info.sha256, None)
        self.assets[asset.info.sha256] = asset
        while len(self.assets) > 24:
            del self.assets[next(iter(self.assets))]

    def _settle(self, result):
        """A commit finished. Show its verified content once nothing newer is queued."""
        self.pending = max(0, self.pending - 1)
        self.handle, asset = result
        self._remember(asset)
        self.asset = asset
        if not self.pending:
            self._show(asset.info)
        self.history.emit()

    def _commit(self, label, work, done):
        """Queue one publication. Later ones assume it, so a failure drops them too."""
        line = self.line_
        if self.submit(label, work, done, self._revert, stale=lambda: line != self.line_, sheet=True) is None:
            return False
        self.pending += 1
        return True

    def _revert(self, _error):
        """Return to the last verified revision, or follow what was published anyway."""
        if self.asset is None:
            return
        self.pending = 0
        self.line_ += 1
        self._show(self.asset.info)
        self.history.emit()
        try:
            moved = self.handle_now() != self.handle
        except EngineError as exc:
            log.warning("project check after a failed edit: %s", exc)
            return
        if moved and self.path:
            self.open_document(self.path)

    def _show(self, info):
        self.info = info
        self.overrides, self.joints = {}, {}
        ids = {o.id for o in info.objects}
        kept = tuple(s for s in self.selection if s in ids)
        clips = {c.id for c in info.rig.clips} if info.rig else set()
        if self.clip_id not in clips:
            self.clip_id = info.rig.active if info.rig else None
        self._posing = None
        self.changed.emit()
        if kept != self.selection:
            self.selection = kept
            self.selected.emit()

    def edit(self, label, changes, *, merge=None, select=None):
        """Commit one operator action as one revision and one undo step."""
        changes = tuple(changes)
        if not changes:
            return False
        if not self.editable:
            self.noticed.emit("warning", "Stop the running preview before editing.")
            return False
        if self.info.authoring is not None:
            document = self.info.document
            agreed = self.consent(self.info)
            if not agreed or not self.editable or self.info.document != document:
                self._show(self.info)  # nothing of a gesture stays on show
                return False
            if self.info.authoring is not None:
                changes = (Detach(op="detach"), *changes)
        if self.run is not None or self.trouble is not None:
            self.discard_run()
        predicted = predict(self.info, changes)
        documents, now = self.documents, self._head()

        def work():
            handle = documents.edit(now(), changes, approved=True, merge=merge)
            return handle, documents.latest[1]

        def done(result):
            self._settle(result)
            if select is not None:
                self.select(select)

        if not self._commit(label, work, done):
            return False
        if predicted is not None:
            self._show(predicted)
        elif self.info.authoring is not None:
            self.info = self.info.model_copy(update={"authoring": None})  # the next edit does not ask again
        self.history.emit()
        return True

    def handle_now(self):
        """Newest checkpoint of the shown document."""
        return self._head()()

    def _head(self):
        """The same for queued work: it stays with this project and document."""
        project, document = self.project, self.handle.reference.artifact_id
        return lambda: head(project.validate(), document)

    def _travel(self, label, stack_name, action):
        stack = getattr(self.documents.history, stack_name) if self.documents else []
        if not stack or not self.editable:
            return
        if self.run is not None or self.trouble is not None:
            self.discard_run()
        target = stack[-1][1].reference.sha256 if not self.pending else None
        documents, document = self.documents, self.handle.reference.artifact_id

        def work():
            return action(approved=True, document=document), documents.latest[1]

        if not self._commit(label, work, self._settle):
            return
        if target in self.assets:
            self.asset = self.assets[target]
            self._show(self.asset.info)
        self.history.emit()

    def undo(self):
        self._travel("Undo", "undo", self.documents.undo) if self.documents else None

    def redo(self):
        self._travel("Redo", "redo", self.documents.redo) if self.documents else None

    def can(self, stack):
        return bool(self.documents and getattr(self.documents.history, stack)) and self.editable

    def save(self, path=None):
        """Export the current checkpoint. An unexpected file on disk is never replaced."""
        if self.info is None:
            return
        target = path or self.path
        expected = self.saved if target == self.path else None
        documents, now = self.documents, self._head()

        def work():
            return target, documents.save(now(), target, expected=expected, approved=True)

        def done(result):
            self.path, self.saved = result
            self.prefs.set_document(self.project.manifest.project, self.path)
            self.prefs.set_saved(self.info.document, self.saved)
            log.info("saved %s", self.path)
            self.noticed.emit("info", f"Saved {self.path}")
            self.history.emit()
            self.files.emit()

        def failed(error):
            if error.reason == "authored_file":
                QTimer.singleShot(0, lambda: self.guarded.emit(target))  # after the reason is on show

        self.submit(f"Save {target}", work, done, failed, sheet=True)

    def keep_part(self, path):
        """Store the selection with its joints, bodies and clips as an asset that any scene can place again."""
        roots = self.roots(self.selection)
        if not roots or not self.editable:
            return
        kept = set(self.subtree(roots))
        # Each step names only the topmost object to delete, because that takes its whole branch.
        above = {o.id: o.parent for o in self.info.objects}
        gone = [oid for oid, parent in above.items() if oid not in kept and (parent is None or parent in kept)]
        worlds, rows = self.worlds()[0], {o.id: i for i, o in enumerate(self.info.objects)}
        targets = {oid: worlds[rows[oid]].copy() for oid in roots}
        origin = targets[roots[0]][:3, 3].copy()
        unit = metres(1, self.info.unit)
        moves = []
        for oid, world in targets.items():
            world[:3, 3] = (world[:3, 3] - origin) / unit
            moves.append(Transform(op="transform", id=oid, value=flat(world)))
        changes = (*(Reparent(op="reparent", id=oid, value=None) for oid in roots if above[oid] is not None),
                   *(Remove(op="remove", id=oid) for oid in gone), *moves)
        project, documents, now = self.project, self.documents, self._head()
        name = self.object(roots[0]).name[:255] or "Part"

        def work():
            handle = documents.copy(project.resolve(now()), name, approved=True)
            documents.edit(handle, changes, approved=True)
            handle = head(project.validate(), handle.reference.artifact_id)
            documents.save(handle, path, approved=True)

        def done(_):
            self.files.emit()
            self.noticed.emit("info", f"Saved {path}. Drag it into a scene to use it again.")

        self.submit(f"Save {path}", work, done, sheet=True)

    def place(self, data, name, position=(0.0, 0.0, 0.0), parent=None, label=None):
        """Add a copy of an SGEO file to the scene. `position` is in metres."""
        if self.info is None:
            return
        unit = metres(1, self.info.unit)
        matrix = np.eye(4)
        matrix[:3, 3] = np.array(position) / unit
        key = uuid4()
        change = Merge(
            op="merge", id=key, name=Path(name).stem.replace("_", " ").capitalize(),
            transform=tuple(map(float, matrix.flat)), source=Source(name=Path(name).name, sha256=digest(data)),
        )
        changes = [change] + ([Reparent(op="reparent", id=key, value=parent)] if parent else [])
        self.edit(label or f"Import {Path(name).name}", changes, merge=data, select=(key,))

    # ---- Selection ----

    def select(self, ids, *, extend=False):
        ids = tuple(ids)
        if extend:
            chosen = list(self.selection)
            for oid in ids:
                chosen.remove(oid) if oid in chosen else chosen.append(oid)
            ids = tuple(chosen)
        ids = tuple(dict.fromkeys(ids))
        if ids != self.selection:
            self.selection = ids
            self.selected.emit()

    def object(self, oid):
        return next((o for o in self.info.objects if o.id == oid), None) if self.info else None

    def children(self, oid):
        return [o.id for o in self.info.objects if o.parent == oid]

    def line(self, oid):
        """The object and its ancestors, nearest first."""
        parents = {o.id: o.parent for o in self.info.objects}
        out = []
        while oid is not None:
            out.append(oid)
            oid = parents[oid]
        return out

    def subtree(self, oids):
        """The objects and everything below them."""
        out, todo = [], list(oids)
        while todo:
            oid = todo.pop()
            if oid not in out:
                out.append(oid)
                todo += self.children(oid)
        return out

    def roots(self, oids):
        """Selected objects without a selected ancestor."""
        chosen, parents = set(oids), {o.id: o.parent for o in self.info.objects}
        out = []
        for oid in oids:
            above = parents.get(oid)
            while above is not None and above not in chosen:
                above = parents.get(above)
            if above is None:
                out.append(oid)
        return out

    def toggle_hidden(self, oids):
        """View only. The document keeps every object."""
        family = frozenset(self.subtree(oids))
        self.hidden = self.hidden - family if family <= self.hidden else self.hidden | family
        self.posed.emit()

    # ---- Pose ----

    @property
    def clip(self):
        return clip_of(self.info.rig, self.clip_id) if self.info and self.info.rig else None

    def _player(self):
        """Cached evaluator for the shown document, clip and live overrides."""
        clip = self.clip if self.workspace == "rigging" else None
        key = (self.info, clip, self.overrides)
        if self._posing is None or any(a is not b for a, b in zip(self._posing[0], key)):
            locals = {k: tuple(np.asarray(v).flat) for k, v in self.overrides.items()}
            self._posing = (key, Player(self.info, clip=clip, locals=locals))
        return self._posing[1]

    def worlds(self):
        """Object world matrices in metres, visibility and joint values, as displayed."""
        if self.info is None:
            return np.zeros((0, 4, 4)), [], {}
        try:
            self._good = self._player().evaluate(self.time if self.workspace == "rigging" else 0.0, self.joints)
        except NativeError:
            # An edit can predict a pose that SLAI is about to reject, such as a curve that
            # overshoots a joint limit. Keep the last valid pose until the commit reports it.
            if self._good is None or len(self._good[0]) != len(self.info.objects):
                raise
        return self._good

    def frames(self):
        """(draw matrices in compiled object order, hidden objects)."""
        if self.asset is None:
            return np.zeros((0, 4, 4)), frozenset()
        if self.run is not None and self.workspace != "rigging":
            return self.run.matrices(self.run_tick), self.hidden
        surfaces = self.asset.index.surfaces
        rest = np.array([s.frame for s in surfaces]).reshape(-1, 4, 4)
        if self.info is self.asset.info and not self.overrides and self.workspace != "rigging":
            return rest, self.hidden
        still = np.array([s.world_si for s in surfaces]).reshape(-1, 4, 4)
        world, visible, _ = self.worlds()
        order = self._player().nodes
        rows = [order.get(s.id) for s in surfaces]
        out, gone = rest.copy(), set()
        for i, row in enumerate(rows):
            if row is None:
                gone.add(surfaces[i].id)
            else:
                out[i] = world[row] @ np.linalg.inv(still[i]) @ rest[i]
                if not visible[row]:
                    gone.add(surfaces[i].id)
        return out, self.hidden | gone

    def world_of(self, oid):
        """Displayed world matrix of one object, following a run."""
        if self.run is not None and self.workspace != "rigging" and oid in self.run.order:
            i = self.run.order.index(oid)
            surface = self.asset.index.surfaces[i]
            rest = np.reshape(surface.frame, (4, 4))
            return self.run.matrices(self.run_tick)[i] @ np.linalg.inv(rest) @ np.reshape(surface.world_si, (4, 4))
        player = self._player()
        return self.worlds()[0][player.nodes[oid]] if oid in player.nodes else None

    @property
    def unit(self):
        """Metres in one document unit."""
        return metres(1, self.info.unit)

    @property
    def at_rest(self):
        """Whether the authored transforms are what the view shows."""
        return self.run is None or self.playing != "run" and self.run_tick == 0

    def local_of(self, oid):
        """Displayed local matrix in document units."""
        obj = self.object(oid)
        if self.workspace != "rigging" and not self.at_rest:
            world = self.world_of(oid)
            above = self.world_of(obj.parent) if obj.parent else np.eye(4)
            local = np.linalg.inv(above) @ world
            local[:3, 3] /= self.unit
            return local
        return np.reshape(self.overrides.get(oid, obj.local), (4, 4))

    def joint_value(self, oid):
        """Displayed joint value in radians or document units."""
        return self.worlds()[2].get(oid, 0.0)

    def set_joint(self, oid, value):
        """Pose a joint: a key at the current time when it is animated, else its rest value."""
        clip = self.clip if self.workspace == "rigging" else None
        try:
            rig = pose_joint(self.info.rig, clip, oid, self.time, value)
        except EngineError as exc:
            self.preview()
            self.noticed.emit("warning", f"Pose joint: {exc}")
            return False
        done = self.edit("Pose joint", [Animate(op="animate", value=rig)])
        if not done:
            self.preview()
        return done

    def chain(self, oid):
        """Joints that can bring an object somewhere, nearest first."""
        return kinematics.chain(self.info, self.info.rig, oid) if self.info else ()

    def reach(self, oid, point):
        """(joint values, miss in metres) that bring an object to a point of the world. Nothing is shown yet."""
        return kinematics.reach(self._player(), self.time, self.worlds()[2], self.chain(oid), oid, point)

    def set_joints(self, label, values):
        """Pose several joints in one step, like `set_joint`."""
        clip = self.clip if self.workspace == "rigging" else None
        self.joints = {}  # compare with what the document says, not with the preview
        shown, rig = self.worlds()[2], self.info.rig
        try:
            for oid, value in values.items():
                if abs(shown.get(oid, np.inf) - value) > 1e-9:
                    rig = pose_joint(rig, clip_of(rig, clip.id) if clip else None, oid, self.time, value)
        except EngineError as exc:
            self.preview()
            self.noticed.emit("warning", f"{label}: {exc}")
            return False
        done = rig != self.info.rig and self.edit(label, [Animate(op="animate", value=rig)])
        if not done:
            self.preview()
        return done

    def preview(self, overrides=None, joints=None):
        """Show uncommitted local matrices (document units) or joint values."""
        self.overrides = overrides or {}
        self.joints = joints or {}
        self.posed.emit()

    # ---- Clip playback ----

    def set_clip(self, identity):
        self.clip_id = identity
        self.time = min(self.time, self.clip.duration if self.clip else 0.0)
        self.playback.emit()
        self.posed.emit()

    def seek(self, seconds):
        duration = self.clip.duration if self.clip else 0.0
        self.time = float(np.clip(seconds, 0.0, duration))
        self.playback.emit()
        self.posed.emit()

    def play_clip(self, on=True):
        if on and self.clip is None:
            self.noticed.emit("warning", "Create or choose an animation clip first.")
            return
        if on and self.time >= self.clip.duration:
            self.time = 0.0
        self.playing = "clip" if on else None
        self._start_clock()

    def _start_clock(self):
        self._stamp, self._debt = time.perf_counter(), 0.0
        self.clock.start() if self.playing else self.clock.stop()
        self.playback.emit()

    def _tick(self):
        now = time.perf_counter()
        elapsed, self._stamp = min(0.25, now - self._stamp), now  # a longer pause is not caught up
        if self.playing == "clip" and self.clip:
            at, duration = self.time + elapsed, self.clip.duration
            if at >= duration:
                if self.loop:
                    at %= duration
                else:
                    at, self.playing = duration, None
                    self.clock.stop()
            self.seek(at)
        elif self.playing == "run" and self.run:
            self._debt += elapsed
            count = int(self._debt / self.run.settings.dt)
            if not count:
                return
            self._debt -= count * self.run.settings.dt
            if self.run.error is not None:  # a native failure stops the preview, not the editor
                self._run_failed(self.run.error)
                return
            # Shown time follows the clock. A scene that is too slow for it runs slower, it does not pile up.
            wanted = min(self.run.total, self.run_tick + count)
            # The physics works on what the next two pictures need while this one is drawn. Without that, every
            # second picture would find nothing new, and a run would show at half its speed.
            self._lead = 2 * count
            self.run.want(max(min(self.run.total, wanted + self._lead), self.run.tick))
            shown = min(wanted, self.run.tick)
            self._paced(elapsed, shown - self.run_tick)
            self.run_tick = shown
            if self.run_tick >= self.run.total:
                self.playing = None
                self.clock.stop()
                log.info("run finished: %d ticks, trajectory %s", self.run.tick, self.run.digest()[:12])
            self.playback.emit()
            self.posed.emit()
        else:
            self.clock.stop()

    # ---- Physics preview ----

    def _run_failed(self, exc):
        error = classify(exc)
        self.stop()
        self.trouble = error
        self.playback.emit()
        log.error("simulation: %s", error, exc_info=exc if error.code == "internal" else None)
        self.noticed.emit("error", f"Simulation: {error}")

    @property
    def edge(self):
        """Whether the newest ticks are on show, apart from the few that the physics is ahead."""
        return self.run.tick - self.run_tick <= (self._lead if self.playing == "run" else 0)

    def _paced(self, seconds, ticks):
        """Measured speed of the preview over about half a second. 1 is real time."""
        self._pacing[0] += seconds
        self._pacing[1] += ticks * self.run.settings.dt
        if self._pacing[0] >= 0.5:
            self.pace, self._pacing = self._pacing[1] / self._pacing[0], [0.0, 0.0]

    def _prepare_run(self, then):
        """Whether a run is there. Otherwise build one on its own thread and call `then` afterwards."""
        if self.run is not None:
            return True
        if self.asset is None or self.pending:
            self.noticed.emit("info", "Wait for the current edit to finish.")
            return False
        self._then = then
        if self.building is None:
            self.trouble = None
            self.building = LiveRun(self.asset, self.settled(), self._built.emit)
            self.playback.emit()
        return False

    def _run_ready(self, live, error):
        if live is not self.building:  # cancelled meanwhile
            live.close()
            return
        self.building, then, self._then = None, self._then, None
        if error is not None:
            self._run_failed(error)
            return
        self.run, self.run_tick = live, 0
        for part in self.run.parts:
            if part.shape == "convex" and len(self.asset.buffers[part.object][0]) > len(part.hull):
                log.info("convex collider of %s uses %d support points",
                         self.object(part.object).name, len(part.hull))
        self.prepared.emit()
        self.playback.emit()
        self.posed.emit()
        if then is not None:
            then()

    def play_run(self):
        if self._prepare_run(self.play_run):
            if self.run_tick >= self.run.total:
                self.run_tick = 0
            self.playing = "run"
            self._start_clock()

    def pause(self):
        if self.playing == "run" and self.run is not None and not self.run.error:
            edge = self.edge
            try:
                newest = self.run.hold(HOLD_SECONDS)
            except EngineError as exc:
                if exc.code != "timeout":
                    self._run_failed(exc)
                    return
                newest = self.run.tick  # the step ends later, and no other one starts
            if edge:
                self.run_tick = newest
        self._then = None
        self.playing = None
        self._start_clock()
        self.posed.emit()

    def step_run(self):
        if not self._prepare_run(self.step_run):
            return
        self.playing = None
        try:
            if self.run_tick >= self.run.tick:
                self.run.advance(1)
            self.run_tick = min(self.run_tick + 1, self.run.tick)
        except Exception as exc:
            self._run_failed(exc)
            return
        self._start_clock()
        self.posed.emit()

    def scrub(self, tick):
        """Show a recorded tick. The physics state does not move."""
        if self.run:
            self.playing = None
            self.clock.stop()
            self.run_tick = int(np.clip(tick, 0, self.run.tick))
            self.playback.emit()
            self.posed.emit()

    def reset_run(self):
        if self.run is None:
            return
        again = self.run_settings.reset == "restart"
        self.playing = None
        try:
            self.run.reset()
        except Exception as exc:
            self._run_failed(exc)
            return
        self.run_tick = 0
        self._start_clock()
        self.posed.emit()
        if again:
            self.play_run()

    def settled(self):
        """The run settings with every automatic choice made for the shown scene."""
        return resolved(self.info, self.run_settings, self.studio.bench.rows.values())

    def discard_run(self):
        self.trouble = None
        if self.building is not None:
            self.building.close()
            self.building = self._then = None
        if self.run is not None:
            self.run.close()
            self.run = None
        self.run_tick = 0
        self.playing = None
        self._start_clock()
        self.posed.emit()

    def stop(self):
        """Leave playback and show the authored scene."""
        self.discard_run()

    def configure_run(self, **values):
        try:
            settings = RunSettings.model_validate({**self.run_settings.model_dump(), **values})
        except ValueError as exc:
            raise EngineError("validation") from exc
        if settings != self.run_settings:
            self.run_settings = settings
            self.discard_run()
            if self.project:
                self.prefs.set_run_settings(self.project.manifest.project, settings)
            self.playback.emit()

    # ---- SLAI requests ----

    def measure(self, a, b, done):
        """Distance between two points in metres, computed by SLAI's SpatialAgent."""
        body = Distance(op="spatial.distance", source=tuple(map(float, a)), target=tuple(map(float, b)))

        documents = self.documents

        def work():
            documents._start()
            return documents.worker.call(body)

        self.submit("Measure distance", work, lambda r: done(r.distance, r.agent))

    def clearance(self, oid, wanted, done):
        """The nearest object to `oid`, and a move that leaves `wanted` metres. Nothing changes until it is accepted."""
        asset, documents = self.asset, self.documents
        if asset is None or self.info is not asset.info or self.overrides or self.pending or not self.at_rest:
            self.noticed.emit("info", "Wait until the last edit is saved and stop the preview, then ask again.")
            return
        family = frozenset(self.subtree([oid]))

        def ask(a, b):
            documents._start()
            return documents.worker.call(Distance(op="spatial.distance", source=a, target=b))

        def work():
            found = clearance(asset, oid, family, wanted)
            if found is None:
                return None
            reply = ask(found.source, found.target)
            if found.move is not None and ask(*found.after).distance < wanted:
                raise EngineError("internal")
            return replace(found, distance=reply.distance, agent=reply.agent)

        self.submit("Check clearance", work, done, sheet=True)

    def accept(self, found):
        """Make the suggested move, only in the exact revision that it was made for."""
        info = self.info
        if (info is None or found.move is None or self.pending or self.asset is None or info is not self.asset.info
                or (info.document, info.revision, info.sha256) != (found.document, found.revision, found.sha256)):
            self.noticed.emit("warning", "The model has changed since this suggestion. Check the clearance again.")
            return False
        worlds = self.worlds()[0]
        target = worlds[[o.id for o in info.objects].index(found.object)].copy()
        target[:3, 3] += found.move
        local = world_locals(info, worlds, {found.object: target})[found.object]
        return self.edit("Keep clearance", [Transform(op="transform", id=found.object, value=flat(local))])


HELD = {
    "bodies": "editable shape dimensions", "params": "parameters", "modifiers": "modifiers", "constraints": "constraints",
    "dimensions": "driving dimensions", "voids": "voids", "links": "linked profiles", "references": "references",
    "materials": "materials", "visibility": "hidden objects", "model": "the editable model",
}


def held(authoring):
    """What only the owner of this model can read or change, in words."""
    return ", ".join(HELD.get(k, k.replace("_", " ")) for k in authoring.holds) or "nothing else"


def provenance(origin):
    """Where an independent copy came from."""
    kept = origin.source
    return (f"Independent copy of a {kept.app} document\nDocument {origin.document}, revision {origin.revision}, in {kept.unit}\n"
            f"SHA-256 {origin.sha256}\nOnly the original has: {held(kept)}")


def predict(info, changes):
    """The next description, when it follows from the change alone. Verified content replaces it."""
    if isinstance(changes[0], Detach):
        info, changes = info.model_copy(update={"authoring": None}), changes[1:]
    objects = {o.id: o for o in info.objects}
    materials, rig = {m.id: m for m in info.materials}, info.rig
    for c in changes:
        if isinstance(c, EditMaterial):
            materials[c.value.id] = c.value
        elif isinstance(c, Animate):
            rig = c.value
        elif c.__class__ in (Rename, Transform, SetComponent, Assign) and c.id in objects:
            field = {Rename: "name", Transform: "local", SetComponent: "component", Assign: "material"}
            objects[c.id] = objects[c.id].model_copy(update={field[c.__class__]: c.value})
        else:
            return None
    return info.model_copy(
        update=dict(objects=tuple(objects.values()), materials=tuple(materials.values()), rig=rig)
    )


def world_locals(info, worlds, targets):
    """Local matrices in document units that place `targets` {id: world in metres}."""
    unit = metres(1, info.unit)
    nodes = {o.id: i for i, o in enumerate(info.objects)}
    out = {}
    for oid, world in targets.items():
        parent = info.objects[nodes[oid]].parent
        above = targets.get(parent, worlds[nodes[parent]]) if parent else np.eye(4)
        local = np.linalg.inv(above) @ world
        local[:3, 3] /= unit
        out[oid] = local
    return out


def flat(matrix):
    out = np.array(matrix, float)
    out[3] = 0, 0, 0, 1
    out[np.abs(out) < 1e-12] = 0.0
    return tuple(map(float, out.flat))


def edit_rig(info):
    return info.rig or Rig()


__all__ = ["Connection", "Session", "authorize", "edit_rig", "flat", "predict", "replace", "world_locals", "UUID"]
