"""User-defined environments of the open project, as the window shows and edits them.

A definition is saved as soon as it is changed. It is then frozen with the newest revision of its
scene in the background, and only that frozen environment can be trained, tested or played.
"""

import logging
from uuid import uuid4

from PySide6.QtCore import QObject, Qt, QTimer, Signal

from ...domain.contracts.authored import Definition
from ...domain.contracts.training import FIXED_SEEDS
from ...projects.environments import alike, assemble, draft, strength
from ...projects.persistence import head
from ...simulation.scene import compile_scene
from ...training.dataset import baseline
from ...training.model_registry import Registry
from ...utils.engine_errors import EngineError, classify

log = logging.getLogger("sengine.environments")
SCENES = 6  # compiled documents that stay in memory
EPISODES = 20  # of a check
KEPT = ("mass", "friction", "strength", "noise", "latency", "spread")  # tuned values that outlive an edit


def proven(root, held, compiled):
    """A frozen environment with saved policies that fits this one as well, when this one has none."""
    others = {k.plan.compiled.key: k for k in held if alike(compiled, k.plan.compiled)}
    if not others.keys() - {compiled.key}:
        return None
    used = {p.latest.spec.parameters.environment: p.latest.checkpoint.created for p in Registry(root).policies()
            if p.latest.spec.parameters.task == "authored"}
    if compiled.key in used:
        return None
    return others.get(max((k for k in others if k in used), key=used.get, default=None))


class Workbench(QObject):
    changed = Signal()  # definitions, their state or their check
    prepared = Signal(str)  # an environment is ready, under its name in the studio
    seen = Signal()  # another scene is ready to be drawn
    _arrived = Signal(object, object, object, object)  # lab, delivery, result, error

    def __init__(self, studio):
        super().__init__(studio)
        self.studio, self.session = studio, studio.session
        self._arrived.connect(self._deliver, Qt.ConnectionType.QueuedConnection)
        self.timer = QTimer(self, singleShot=True, interval=250)
        self.timer.timeout.connect(self._refresh)
        self.clear()

    def clear(self):
        self.timer.stop()
        self.rows, self.damaged = {}, []
        self.kinds = {}  # name: the frozen environment's task class. It stays usable while it is held.
        self.scenes = {}  # name: solids and joints of the scene, also when the definition does not fit them
        self.problems = {}  # name: why it cannot be used
        self.refused = False  # the last change was not accepted
        self.checks = {}  # key: results of the comparison controllers
        self.assets = {}  # sha256: compiled document
        self.alike = {}  # key: sha256 of a newer revision whose solids are the same
        self.waiting = set()  # names that are being frozen
        self.checking = None
        self.wanted = set()  # scenes on their way, or not in the project any more
        self.stale = set()

    # ---- Background work ----

    def _run(self, work, done):
        """Run `work` on the records thread and `done(result, error)` here, if the project is still open."""
        lab = self.studio.lab

        def execute():
            result = error = None
            try:
                result = work()
            except BaseException as exc:
                error = classify(exc)
                log.warning("%s", error, exc_info=error.code == "internal")
            try:
                self._arrived.emit(lab, done, result, error)
            except RuntimeError:  # the window is gone
                pass

        self.studio.reader.submit(execute)

    def _deliver(self, lab, done, result, error):
        if lab is not None and lab is self.studio.lab:
            done(result, error)

    # ---- Definitions ----

    def load(self):
        """Read what the project has. Frozen environments that results use stay available as well."""
        rows, self.damaged = self.studio.lab.environments.list()
        self.rows = {d.id.hex: d for d in rows}
        if self.damaged:
            self.session.noticed.emit("warning", f"{len(self.damaged)} damaged environment files were left out.")
        self.changed.emit()

    def create(self, name="Environment"):
        """A complete first environment for the scene that is open."""
        info = self.session.info
        if info is None or self.studio.lab is None:
            self.session.noticed.emit("warning", "Open a scene first.")
            return

        def ready(asset):
            self._run(lambda: draft(asset, name), done)

        def done(found, error):
            if error is None:
                error = self._save(found)
            if error is not None:
                self.session.noticed.emit("error", f"New environment: {error}")
                return
            self.changed.emit()
            self.studio.choose(found.id.hex)

        self._with_asset(info.document, ready)

    def _save(self, definition):
        try:
            self.studio.lab.environments.save(definition)
        except (EngineError, OSError) as exc:
            return classify(exc)
        self.rows[definition.id.hex] = definition
        return None

    def duplicate(self, name):
        old = self.rows[name]
        new = old.model_copy(update={"id": uuid4(), "name": f"{old.name[:75]} copy"})
        error = self._save(new)
        if error:
            self.session.noticed.emit("error", f"Duplicate: {error}")
            return
        self.changed.emit()
        self.studio.choose(new.id.hex)

    def remove(self, name):
        """Results of the environment stay, with the frozen copy that they refer to."""
        self.studio.lab.environments.remove(self.rows[name].id)
        for table in (self.rows, self.kinds, self.scenes, self.problems):
            table.pop(name, None)
        self.studio.leave(name)
        self.changed.emit()

    def edit(self, name, **values):
        """Change a definition. An impossible combination is refused and leaves it as it was."""
        old = self.rows[name]
        try:
            new = Definition.model_validate({**old.__dict__, **values})
        except ValueError as exc:
            text = getattr(exc, "errors", lambda: [{}])()[0].get("msg", "").removeprefix("Value error, ")
            return self._refuse(f"{text or 'invalid value'}.")
        if new == old:
            return True
        error = self._save(new)
        if error:
            return self._refuse(error)
        if self.refused:  # replaces the message about the mistake
            self.session.noticed.emit("info", "Environment: change saved.")
            self.refused = False
        if {k for k in values if getattr(new, k) != getattr(old, k)} != {"name"} or name in self.problems:
            self.soon(name)
        self.changed.emit()
        return True

    # ---- Freezing ----

    def soon(self, name):
        """Freeze again after a short rest, so that a turning wheel does not start a compile for each step."""
        self.stale.add(name)
        self.timer.start()

    def scene_changed(self):
        """The shown document has another revision."""
        info, name = self.session.info, self.studio.task
        definition = self.rows.get(name)
        if info is None or definition is None or definition.document != info.document:
            return
        kind = self.kinds.get(name)
        if kind is None or self.scenes[name][0][0] != info.sha256:
            self.soon(name)
            self.changed.emit()

    def _refresh(self):
        stale, self.stale = self.stale, set()
        for name in stale:
            if name in self.rows:
                self.freeze(name)

    def state(self, name):
        """None when the environment can be used, or the reason why not."""
        if name not in self.rows:
            return None
        if name in self.waiting or name in self.stale:
            return "The environment is being prepared."
        return self.problems.get(name) or (None if name in self.kinds else "The environment is not prepared yet.")

    def _refuse(self, text):
        self.refused = True
        self.session.noticed.emit("error", f"Environment: {text}")
        self.changed.emit()
        return False

    def freeze(self, name):
        """Compile the scene as it is now and check the definition against it."""
        definition = self.rows[name]
        self.waiting.add(name)
        self.changed.emit()

        def ready(asset):
            known, held = self.scenes.get(name), tuple(self.studio.lab.environments.held.values())
            root = self.studio.lab.root

            def work():
                scene = known[1] if known and known[0] == (asset.info.sha256, definition.density) \
                    else compile_scene(asset, definition.density)
                try:
                    compiled, kind = assemble(asset, definition, scene)
                    return scene, proven(root, held, compiled) or kind, None
                except EngineError as exc:
                    return scene, None, exc

            self._run(work, lambda result, error: done(asset, result, error))

        def done(asset, result, error):
            self.waiting.discard(name)
            if self.rows.get(name) is not definition:
                if name in self.rows and name not in self.stale:
                    self.soon(name)
                self.changed.emit()
                return
            scene, kind, problem = result or (None, None, None)
            if scene is not None:
                self.scenes[name] = (asset.info.sha256, definition.density), scene
            error = error or problem
            if error is not None:
                self.problems[name] = str(error)
                self.studio.unready(name)
            else:
                self.problems.pop(name, None)
                if kind.plan.scene.sha256 != asset.info.sha256:
                    self.alike[kind.plan.compiled.key] = asset.info.sha256
                before = self.kinds.get(name)
                self.kinds[name] = kind
                self.studio.adopt(name, kind.plan.compiled, before.plan.compiled if before else None)
                self.prepared.emit(name)
            self.changed.emit()

        def missing(error):
            self.waiting.discard(name)
            self.problems[name] = f"Its scene cannot be opened. {error}"
            self.studio.unready(name)
            self.changed.emit()

        self._with_asset(definition.document, ready, missing)

    def check(self, name):
        """Play fixed episodes with the reference controller and at random."""
        kind = self.kinds.get(name)
        if kind is None or self.checking is not None:
            return
        key, parameters = kind.plan.compiled.key, self.studio.current
        self.checking = name

        def done(found, error):
            self.checking = None
            if error is not None:
                self.session.noticed.emit("error", f"Check: {error}")
            else:
                self.checks[key] = found
            self.changed.emit()

        self._run(lambda: (parameters, [baseline(parameters, c, "fixed", FIXED_SEEDS[:EPISODES])
                                        for c in ("reference", "random")]), done)
        self.changed.emit()

    def place(self, name, oid):
        """Where the origin of an object is while the scene rests."""
        definition = self.rows[name]
        asset = self.assets.get(self.scenes[name][0][0])
        if asset is None:
            asset = self.session.asset if self.session.info.document == definition.document else None
        surface = next((s for s in asset.index.surfaces if s.id == oid), None) if asset else None
        return tuple(round(surface.frame[i], 4) for i in (3, 7, 11)) if surface else (0.0, 0.0, 0.0)

    def load_of(self, name, oid):
        """A motor strength that can hold what hangs on a joint."""
        scene = self.scenes[name][1]
        return strength(scene.parts, scene.joint(oid))[0]

    # ---- Scenes ----

    def _remember(self, asset):
        self.assets.pop(asset.info.sha256, None)
        self.assets[asset.info.sha256] = asset
        while len(self.assets) > SCENES:
            del self.assets[next(iter(self.assets))]

    def _with_asset(self, document, ready, missing=None):
        """Call `ready(asset)` with the newest revision of a document of this project."""
        session = self.session

        def found(asset):
            self._remember(asset)
            ready(asset)

        def failed(error):
            if missing is not None:
                missing(error)

        asset = session.asset
        if asset is not None and not session.pending and asset.info.document == document:
            found(asset)
            return
        project, documents = session.project, session.documents
        if documents is None:
            failed(EngineError("capability"))
            return

        def work():
            handle = head(project.validate(), document)
            if handle is None:
                raise EngineError("reference")
            return documents.compile(handle)[0]

        if session.submit("Prepare environment", work, found, failed, quiet=True) is None:
            failed(EngineError("conflict"))

    def scenery(self, compiled):
        """The authored geometry behind a frozen environment, or None while it is not here.

        Colliders are drawn until it arrives, and also when the project no longer has that revision.
        """
        sha = self.alike.get(compiled.key, compiled.scene.sha256)
        for asset in (self.assets.get(sha), self.session.assets.get(sha)):
            if asset is not None:
                return asset
        session, key = self.session, (compiled.scene.document, sha)
        if session.documents is None or key in self.wanted:
            return None
        self.wanted.add(key)
        project, documents = session.project, session.documents

        def work():
            handle = next((h for h in project.validate().artifacts if h.reference.sha256 == sha
                           and h.reference.artifact_id == compiled.scene.document), None)
            return documents.compile(handle)[0] if handle else None

        def done(asset):
            if asset is not None:
                self._remember(asset)
                self.wanted.discard(key)
                self.seen.emit()

        session.submit("Load scene", work, done, quiet=True)
        return None


__all__ = ["EPISODES", "KEPT", "Workbench"]
