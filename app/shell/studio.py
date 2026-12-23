"""Training, experiments and play for the open project. Panels observe signals and call methods.

The studio holds no results of its own. Everything it shows comes from the project's Lab,
the same object that the command line uses.
"""

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from PySide6.QtCore import QObject, Qt, QTimer, Signal

from ... import bootstrap
from ...api.endpoints.jobs import Lab
from ...domain.contracts.behavior import Bindings
from ...domain.contracts.environment import AuthoredParameters, DropParameters, ReachParameters, task_key
from ...domain.contracts.training import FIXED_SEEDS, HELD_OUT_SEEDS, TrainingSpec
from ...experiments import evidence
from ...experiments.evidence import Evidence
from ...games.game_project import GameProject
from ...games.play_session import Play
from ...integrations.slai.client import State
from ...settings import load_settings
from ...simulation.recording import Recording, goal_line, poses, record, solids
from ...simulation.tasks import environment_of, task_type
from ...training.model_registry import Registry, across
from ...utils.engine_errors import EngineError, classify
from .workbench import KEPT, Workbench

log = logging.getLogger("sengine.studio")
TITLES = {"arm-reach": "Robot arm: reach the target", "drop-target": "Falling ball: land on the line"}
SPEEDS = {"arm-reach": 1.0, "drop-target": 0.25}


@dataclass(frozen=True)
class View:
    """What a round looks like after one decision."""

    frames: tuple
    mask: tuple
    measures: dict
    totals: dict
    reward: float
    decisions: int
    counts: dict
    advised: int
    done: bool
    outcome: str | None
    blocked: bool = False
    played: object = None


@dataclass
class Series:
    """Training jobs that differ only in the seed of the learner."""

    name: str
    spec: object
    count: int
    models: list
    result: str = ""


class Round(QObject):
    """One live round. Its native world lives on the studio's background thread."""

    changed = Signal()
    framed = Signal(object)  # matrices of one native tick
    _arrived = Signal(object, object, object)  # what, result, error

    def __init__(self, studio, parameters, seed, driver, policy, speed):
        super().__init__(studio)
        self.studio, self.lab, self.parameters, self.seed = studio, studio.lab, parameters, seed
        self.driver, self.policy, self.speed = driver, policy, speed
        self.environment = environment_of(parameters)
        self.state = "starting"  # running, paused, thinking, finished, failed, closed
        self.message = ""
        self.view = self.solids = self.goal = self.advice = None
        self.play_kind = task_type(parameters)  # an edited environment does not change a running round
        self.held = []
        self.play = self.job = None
        self.busy = self.asked = False
        self.frames = []
        self._arrived.connect(self._done, Qt.ConnectionType.QueuedConnection)
        self.clock = QTimer(self)
        self.clock.setTimerType(Qt.TimerType.PreciseTimer)
        self.clock.setInterval(8)
        self.clock.timeout.connect(self._tick)
        self.due = 0.0
        self._submit("start", self._start)

    # ---- Background thread ----

    def _submit(self, what, work):
        self.busy = True

        def execute():
            result = error = None
            try:
                result = work()
            except BaseException as exc:
                error = classify(exc)
                log.warning("round: %s", error, exc_info=error.code == "internal")
            try:
                self._arrived.emit(what, result, error)
            except RuntimeError:  # the window is gone
                pass

        self.studio.pool.submit(execute)

    def _start(self):
        if self.parameters.task == "authored":  # the finished round refers to it
            self.lab.keep(self.play_kind.plan.compiled)
        if self.driver == "policy":
            self.job = self.lab.policy(*self.policy)
        self.play = Play(self.parameters, self.seed, self.driver, self.job)
        self.trace = [poses(self.play.task)]
        self.play.task.watch = lambda task: self.trace.append(poses(task))
        return self._look(), solids(self.play.task), goal_line(self.play.task)

    def _look(self, blocked=False):
        play, task = self.play, self.play.task
        frames, self.trace[:] = tuple(self.trace), []
        played = None
        if task.done:
            played = play.finish()
            self._release()
            self.lab.game.add(played)
        return View(frames=frames, mask=task.mask(), measures=task.measures(), totals=dict(task.totals),
                    reward=play.reward, decisions=task.decisions, counts=dict(play.decisions), advised=play.advised,
                    done=task.done, outcome=task.outcome, blocked=blocked, played=played)

    def _turn(self, action):
        play = self.play
        blocked = self.driver == "player" and action is not None and not play.task.mask()[action]
        if blocked:  # the joint is at its limit: the key is refused and the arm holds
            play.decisions["rejected"] += 1
            action = None
        play.turn(action)
        return self._look(blocked)

    def _advise(self):
        return self.lab.advise(self.play)

    def _accept(self, advice):
        self.play.commit(advice, self.lab.worker("simulation.study"))
        return self._look()

    def _release(self):
        job, self.job = self.job, None
        if job is not None:
            job.stop()

    # ---- Interface thread ----

    @property
    def active(self):
        return self.state in ("starting", "running", "paused", "thinking")

    def _tick(self):
        now = time.monotonic()
        latest = None
        while self.frames and now >= self.next_frame:  # a slow display skips ticks and keeps the time
            latest = self.frames.pop(0)
            self.next_frame += self.environment.timestep / self.speed
        if latest is not None:
            self.framed.emit(latest)
        elif not self.frames and now > self.next_frame + 0.1:  # a slow answer: do not hurry to catch up
            self.next_frame = now
        if self.frames:
            return
        if self.view.done:
            self.clock.stop()
            self._set("finished")
        elif self.asked and not self.busy:
            self.asked = False
            self._submit("advise", self._advise)
        elif self.state == "running" and not self.busy:
            self._submit("turn", lambda a=self.held[-1] if self.held else None: self._turn(a))

    def _done(self, what, result, error):
        self.busy = False
        if self.state == "closed":
            return
        if error is not None:
            if what in ("advise", "accept"):
                self.advice = None
                self.message = str(error)
                self._set("paused")
            else:
                self.message = str(error)
                self.clock.stop()
                self._set("failed")
                self.studio.session.noticed.emit("error", f"Round: {error}")
            return
        if what == "advise":
            self.advice = result
            self._set("paused")
            return
        if what == "start":
            self.view, self.solids, self.goal = result
            self.framed.emit(self.view.frames[-1])
            self.next_frame = time.monotonic()
            self.clock.start()
            self._set("running")
            return
        self.view = result
        self.advice = None
        self.frames += result.frames
        self.changed.emit()

    def _set(self, state):
        self.state = state
        self.changed.emit()

    def key(self, action, down):
        """A bound key went down or up. The newest held key counts."""
        if action in self.held:
            self.held.remove(action)
        if down:
            self.held.append(action)

    def pause(self, on=None):
        on = self.state == "running" if on is None else on
        if on and self.state == "running":
            self._set("paused")
        elif not on and self.state == "paused":
            self.message = ""
            self._set("running")

    def advise(self):
        """Pause and ask the Simulation Agent to try every legal action."""
        if self.state not in ("running", "paused") or self.view.done:
            return False
        self.message, self.advice, self.asked = "", None, True
        self._set("thinking")  # the question goes out when the decision under way has ended
        return True

    def accept(self):
        advice = self.advice
        if advice is None or self.busy or self.state != "paused":
            return False
        self._submit("accept", lambda: self._accept(advice))
        return True

    def close(self):
        if self.state != "closed":
            self.clock.stop()
            self.state = "closed"
            self.studio.pool.submit(self._end)

    def _end(self):
        try:
            self._release()
        except EngineError as exc:
            log.warning("policy session end was not confirmed: %s", exc)


class Studio(QObject):
    changed = Signal()  # settings, permission or project
    trained = Signal()  # training progress
    tested = Signal()  # experiment progress
    listed = Signal()  # saved policies, experiments or rounds
    staged = Signal()  # another recording to show
    played = Signal()  # round started, moved or ended
    _poked = Signal(str, object)
    _ready = Signal(object, object, object)
    _checked = Signal(object, object, object)
    _watched = Signal(object, object, object)
    _finished = Signal(object, object, object, object)
    _granted = Signal(object, bool, object)

    def __init__(self, session):
        super().__init__(session)
        self.session = session
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="sengine-studio")
        self.reader = ThreadPoolExecutor(1, thread_name_prefix="sengine-records")
        self._poked.connect(self._progress, Qt.ConnectionType.QueuedConnection)
        self._ready.connect(self._loaded, Qt.ConnectionType.QueuedConnection)
        self._checked.connect(self._answer, Qt.ConnectionType.QueuedConnection)
        self._granted.connect(self._permission, Qt.ConnectionType.QueuedConnection)
        self._watched.connect(self._show_watched, Qt.ConnectionType.QueuedConnection)
        self._finished.connect(self._finish, Qt.ConnectionType.QueuedConnection)
        self.bench = Workbench(self)
        session.changed.connect(self.bench.scene_changed)
        self._clear()

    def _clear(self):
        self.lab = self.round = self.recording = None
        self.task = "arm-reach"
        self.parameters = {"arm-reach": ReachParameters(), "drop-target": DropParameters()}
        self.learning = {k: TrainingSpec.preset(p) for k, p in self.parameters.items()}
        self.bench.clear()
        self.policies, self.experiments, self.damaged = [], [], []
        self.best_round = self.rounds = None
        self.allowed = False
        self._seen = {}
        self._order = 0
        self.series = None  # training jobs that repeat each other from different seeds

    # ---- Project ----

    def open(self, project):
        session = self.session

        def make(training):
            link = session.link
            if link.missing():
                raise EngineError("capability")
            return bootstrap.make_worker(project, load_settings(project=project.root, **session.options), link.root,
                                         link.python, link.state, link.key, lab=True, training=training)

        training = load_settings(project=project.root, **session.options).training
        allowed = training.enabled
        try:
            self.lab = Lab(project, make, training=allowed, lanes=training.lanes)
        except EngineError as exc:
            session.noticed.emit("error", f"Policies, experiments and rounds: {exc}")
        self.allowed = allowed
        if self.lab is not None:
            self.bench.load()
        self.reload()
        self.show_start()
        self.changed.emit()

    def release(self):
        """Forget the project. Returns the slow part, to run before the project closes."""
        lab, current = self.lab, self.round
        if current is not None:
            current.close()
        self._clear()
        for signal in (self.changed, self.trained, self.tested, self.listed, self.staged, self.played):
            signal.emit()
        if lab is None:
            return lambda: None
        waiting = self.pool.submit(lambda: None)  # behind the end of the round

        def close():
            try:
                waiting.result(20)
            except TimeoutError:
                log.warning("the round did not end in time")
            if not lab.close():
                log.warning("a job did not end in time")

        return close

    def shutdown(self):
        self.pool.shutdown(wait=True)
        self.reader.shutdown(wait=True)

    def worker_text(self):
        """Observed state of the lab's own worker process."""
        if self.session.link.missing():
            return "not configured"
        worker = self.lab.process if self.lab else None
        if worker is None:
            return "starts with the first job"
        if worker.state in (State.READY, State.DEGRADED):
            return "ready" if worker.process.poll() is None else "stopped unexpectedly"
        return worker.state.value.lower()

    def why_not(self):
        """The reason why no job can start, or None."""
        if self.lab is None:
            return "Open a project first."
        missing = self.session.link.missing()
        if missing:
            return f"SLAI worker is not configured. {missing}"
        if self.lab.busy():
            return "Another job is running."
        return self.unplayable()

    def unplayable(self):
        """The reason why the chosen task cannot be used at all, or None."""
        if self.lab is None:
            return "Open a project first."
        return self.bench.state(self.task)

    # ---- Settings ----

    @property
    def current(self):
        """The parameters of the chosen task, or None while its environment cannot be used."""
        return self.parameters.get(self.task)

    @property
    def kind(self):
        """The parameter contract of the chosen task."""
        return type(self.current) if self.current is not None else AuthoredParameters

    @property
    def environment(self):
        return environment_of(self.current) if self.current is not None else None

    @property
    def taught(self):
        """Learner and budget for the chosen task."""
        return self.learning.get(self.task) or self.learning["arm-reach"]

    def tasks(self):
        """(title, name) of everything that can be chosen.

        Names are those of the built-in tasks, the identity of a definition of this project, or the key
        of an earlier version of an environment that saved policies were trained in.
        """
        out = [(title, name) for name, title in TITLES.items()]
        if self.lab is None:
            return out
        rows = sorted(self.bench.rows.items(), key=lambda r: r[1].name.lower())
        out += [(d.name, name) for name, d in rows]
        now = {kind.plan.compiled.key for kind in self.bench.kinds.values()}
        used = {p.latest.spec.parameters.environment for p in self.policies if p.latest.spec.parameters.task == "authored"}
        return out + [(f"{c.definition.name} (version {c.key[:6]})", c.key) for c in self.lab.environments.all()
                      if c.key in used - now or c.key == self.task]

    def title(self, parameters):
        """What a task is called in lists of results."""
        if parameters.task != "authored":
            return TITLES[parameters.task]
        try:
            return task_type(parameters).plan.compiled.definition.name
        except EngineError:
            return "Environment that is not in this project"

    def choose(self, task):
        if task == self.task:
            return
        self.task = task
        if task in self.bench.rows:
            self.bench.freeze(task)
        elif task not in self.parameters:
            self.adopt(task, self.lab.environments.get(task))
        self.show_start()
        self.changed.emit()

    def leave(self, task):
        """A definition was removed."""
        for held in (self.parameters, self.learning):
            held.pop(task, None)
        if self.task == task:
            self.choose("arm-reach")

    def unready(self, task):
        self.parameters.pop(task, None)
        if task == self.task:
            self.changed.emit()

    def adopt(self, task, compiled, before=None):
        """Use a frozen environment under `task`. Tuned physics and keys carry over from its last version."""
        old, spec = self.parameters.get(task), self.learning.get(task)
        kept = {k: getattr(old, k) for k in KEPT} if old is not None else {}
        now = self.parameters[task] = compiled.parameters(**kept)
        self.learning[task] = spec.model_copy(update={"parameters": now}) if spec else TrainingSpec.preset(now)
        earlier = [before] if before is not None else [
            c for c in self.lab.environments.all() if c.definition.id == compiled.definition.id]
        self._carry_keys(compiled, [c for c in earlier if c.key != compiled.key])
        if task == self.task:
            if old is None or old.environment != now.environment:
                self.show_start()
            self.changed.emit()

    def _carry_keys(self, compiled, earlier):
        game = self.lab.game
        chosen = {b.task: b for b in game.game.bindings}
        found = next((chosen[c.task] for c in earlier if c.task in chosen), None)
        if found is None or compiled.task in chosen:
            return
        names = {a.name for a in environment_of(compiled.parameters()).actions}
        keys = tuple(k for k in found.keys if k.action in names)
        if keys:
            self.guard("Keys", lambda: game.bind(Bindings(task=compiled.task, keys=keys)))

    def _hold(self):
        """Store the chosen environment, because a job is about to refer to it."""
        kind = self.bench.kinds.get(self.task)
        if kind is not None:
            self.lab.keep(kind.plan.compiled)

    def tune(self, **values):
        """Change task parameters. They are shared by training, experiments and play."""
        base = self.current
        if base is None:
            return
        self.parameters[self.task] = type(base).model_validate({**base.model_dump(), **values})
        self.show_start()
        self.changed.emit()

    def teach(self, learner=None, budget=None):
        spec = self.taught
        self.learning[self.task] = TrainingSpec(
            parameters=spec.parameters, learner=type(spec.learner)(**{**spec.learner.model_dump(), **(learner or {})}),
            budget=type(spec.budget)(**{**spec.budget.model_dump(), **(budget or {})}))
        self.changed.emit()

    def allow(self, on):
        """The operator's permission to train. It lasts until the project closes."""
        self.end_round()  # a policy round uses the worker process that is replaced
        lab = self.lab

        def execute():
            error = None
            try:
                lab.allow_training(on)
            except EngineError as exc:
                error = exc
            try:
                self._granted.emit(lab, on, error)
            except RuntimeError:  # the window is gone
                pass

        self.pool.submit(execute)  # behind the end of that round

    def _permission(self, lab, on, error):
        if lab is not self.lab:
            return
        if error is None:
            self.allowed = on
            log.warning("training %s by the operator", "allowed" if on else "blocked")
        else:
            self.session.noticed.emit("error", f"Training permission: {error}")
        self.changed.emit()

    def guard(self, label, work):
        try:
            return work()
        except (EngineError, ValueError) as exc:
            self.session.noticed.emit("error", f"{label}: {classify(exc)}")
            return None

    # ---- Training ----

    @property
    def trainer(self):
        return self.lab.trainer if self.lab else None

    @property
    def runner(self):
        return self.lab.runner if self.lab else None

    def train(self, name, start=None, repeats=1):
        """Start learning from zero, or continue a saved version `(model, version)`.

        With `repeats` the same job runs again from the next seeds, and the spread is reported at the end.
        """
        job = self._train(name, start)
        self.series = Series(name, self.trainer.spec, repeats, [job.model]) if job and repeats > 1 else None
        return job

    def _next(self):
        """The job of a series ended. Start the next one, or say what all of them measured."""
        series = self.series
        if series is None:  # the project closed meanwhile
            return
        if self.lab.busy():  # the ended job is still letting go of the worker
            QTimer.singleShot(50, self._next)
            return
        if self.trainer.progress.state != "finished" or self.trainer.model != series.models[-1]:
            self.series = None  # stopped by the operator or by a failure
            return
        if len(series.models) == series.count:
            def done(found):
                series.result = str(found)
                self.session.noticed.emit("info", series.result)
                self.trained.emit()

            registry = self.lab.registry
            self._work("Repeats", lambda: across([registry.policy(m) for m in series.models]), done)
            return
        learner = series.spec.learner.model_copy(update={"seed": series.spec.learner.seed + len(series.models)})
        job = self._train(f"{series.name}, seed {learner.seed}", spec=series.spec.model_copy(update={"learner": learner}))
        if job is None:
            self.series = None
        else:
            series.models.append(job.model)

    def _train(self, name, start=None, spec=None):
        if self.current is None:
            return None
        spec = spec or self.taught.model_copy(update={"parameters": self.current})
        model, version = start or (None, None)
        job = self.guard("Training", lambda: (self._hold(), self.lab.train(
            spec, name, model=model, version=version, changed=self._poker("train")))[1])
        self.trained.emit()
        return job

    def experiment(self, spec, name):
        job = self.guard("Experiment", lambda: (
            self._hold(), self.lab.experiment(spec, name, changed=self._poker("test")))[1])
        self.tested.emit()
        return job

    def _poker(self, what):
        """Tell the interface thread that a job of this lab moved. A job of a closed project is ignored."""
        lab = self.lab

        def poke():
            try:
                self._poked.emit(what, lab)
            except RuntimeError:  # the window is gone
                pass

        return poke

    def _progress(self, what, lab):
        if lab is None or lab is not self.lab or (self.trainer if what == "train" else self.runner) is None:
            return
        if what == "train":
            now = self.trainer.progress
            seen = self._seen.get("train")
            marks = (self.trainer.id, now.state in ("finished", "stopped", "timed-out", "failed"), now.versions, now.best)
            if marks != seen:
                self._seen["train"] = marks
                self.reload()
                if marks[1] and (seen is None or not seen[1]):
                    level = "error" if now.state == "failed" else "info"
                    self.session.noticed.emit(level, f"Training {now.state.replace('-', ' ')}. {now.message}".strip())
                    if self.series is not None:
                        QTimer.singleShot(0, self._next)
            if now.shown and now.shown != self._seen.get("shown"):
                self._seen["shown"] = now.shown
                step, split, seed, actions = now.shown
                self.show_episode(self.trainer.spec.parameters, seed, actions,
                                  f"{self.trainer.name}, step {step}: first {split} evaluation episode")
            self.trained.emit()
            return
        now = self.runner.status
        if now.state != "running" and self._seen.get("test") != self.runner.id:
            self._seen["test"] = self.runner.id
            self.reload()
            if now.result is not None:
                self.show_experiment(now.result)
            self.session.noticed.emit("error" if now.state == "failed" else "info",
                                      f"Experiment {now.state}. {now.message}".strip())
        self.tested.emit()

    # ---- Saved results ----

    def _read(self, what, work):
        lab = self.lab

        def execute():
            result = error = None
            try:
                result = work()
            except BaseException as exc:
                error = classify(exc)
            try:
                self._ready.emit((lab, what), result, error)
            except RuntimeError:
                pass

        self.reader.submit(execute)

    def reload(self):
        if self.lab is None:
            return
        root, project = self.lab.root, self.lab.project.manifest.project

        def work():
            policies = Registry(root, project).policies()
            experiments, bad = Evidence(root).all()
            return policies, experiments, [*(f"{p.name}: {v}" for p in policies for v in p.damaged), *bad], \
                GameProject(root, project)

        self._read("records", work)

    def _loaded(self, key, result, error):
        lab, what = key
        if lab is not self.lab or lab is None:
            return
        if error is not None:
            self.session.noticed.emit("error", f"{'Saved results' if what == 'records' else 'Replay'}: {error}")
            return
        if what == "records":
            self.policies, self.experiments, damaged, game = result
            if damaged and damaged != self.damaged:
                self.session.noticed.emit("warning", f"{len(damaged)} damaged result files were left out.")
            self.damaged = damaged
            self.rounds = game.game.rounds
            self.best_round = game.best
            self.listed.emit()
        elif what == self._order:
            self.recording = result
            self.staged.emit()

    def version(self, model, version):
        for policy in self.policies:
            if policy.model == model:
                return next((v for v in policy.versions if v.checkpoint.version == version), None)
        return None

    def usable(self, task=None):
        """Policies that were trained for the chosen task, or for one named by its key."""
        if task is None:
            if self.current is None:
                return []
            task = task_key(self.current)
        return [p for p in self.policies if task_key(p.latest.spec.parameters) == task]

    # ---- Showing ----

    def show_episode(self, parameters, seed, actions, title):
        self._order += 1
        try:
            held = task_type(parameters)  # an environment stays usable while someone holds it
        except EngineError as exc:
            self.session.noticed.emit("error", f"Replay: {exc}")
            return
        self._read(self._order, lambda held=held: record(parameters, seed, actions, title))

    def show_start(self):
        if self.lab is not None and self.current is not None:
            self.show_episode(self.current, FIXED_SEEDS[0], (), "Start of an episode")

    def show_experiment(self, experiment):
        first = experiment.groups[0]
        self.show_episode(first.parameters, first.scores[0].seed, experiment.replay,
                          f"{experiment.name}: first episode, {first.label.lower()}, {first.controller}")

    def show_round(self, played):
        self.show_episode(played.parameters, played.score.seed, played.actions,
                          f"Round with seed {played.score.seed}, {played.driver}")

    def reproduce(self, experiment, done):
        """Repeat the recorded episodes in this process and compare their trajectories."""
        lab = self.lab

        def execute():
            try:
                same = Evidence.reproduce(experiment)
            except Exception as exc:
                log.warning("reproduce: %s", classify(exc), exc_info=True)
                same = False
            try:
                self._checked.emit(lab, done, same)
            except RuntimeError:  # the window is gone
                pass

        self.reader.submit(execute)

    def _answer(self, lab, done, same):
        if lab is self.lab:
            done(same)

    def watch(self, model, version):
        """Let a saved version act in the first held-out episode and show what it did."""
        lab, saved = self.lab, self.version(model, version)

        def execute():
            result = error = None
            try:
                job = lab.policy(model, version)
                try:
                    play = Play(saved.spec.parameters, HELD_OUT_SEEDS[0], "policy", job)
                    while not play.done:
                        play.turn()
                finally:
                    job.stop()
                result = (saved.spec.parameters, HELD_OUT_SEEDS[0], tuple(play.task.actions),
                          f"{saved.name} {version[:9]}: first held-out episode")
            except BaseException as exc:
                error = classify(exc)
            try:
                self._watched.emit(lab, result, error)
            except RuntimeError:
                pass

        self.session.noticed.emit("info", f"Asking {saved.name} {version[:9]} to act…")
        self.pool.submit(execute)

    def _show_watched(self, lab, result, error):
        if lab is not self.lab:
            return
        if error is not None:
            self.session.noticed.emit("error", f"Replay: {error}")
        else:
            self.show_episode(*result)

    # ---- Files ----

    def _work(self, label, work, done, pool=None):
        """Run `work` away from the window, then `done(result)` in it, if the project is still open."""
        lab = self.lab

        def finish(result, error):
            if error is not None:
                self.session.noticed.emit("error", f"{label}: {error}")
            else:
                done(result)

        def execute():
            result = error = None
            try:
                result = work()
            except BaseException as exc:
                error = classify(exc)
                log.warning("%s: %s", label, error, exc_info=error.code == "internal")
            try:
                self._finished.emit(lab, finish, result, error)
            except RuntimeError:  # the window is gone
                pass

        (pool or self.reader).submit(execute)

    def _finish(self, lab, finish, result, error):
        if lab is not None and lab is self.lab:
            finish(result, error)

    def _written(self, path):
        self.session.noticed.emit("info", f"Exported {path.name}")

    def export_policy(self, model, version, path):
        """The weights leave the worker process, so this may start it."""
        lab = self.lab

        def work():
            if path.exists():  # the operator agreed to replace it
                path.unlink()
            lab.export_policy(model, version, path)

        self._work("Export policy", work, lambda _: self._written(path), self.pool)

    def export_experiment(self, experiment, path):
        lab = self.lab
        self._work("Export experiment", lambda: evidence.export(experiment, lab.environments, path),
                   lambda _: self._written(path))

    def bring(self, path):
        """Add an exported policy or experiment. Both are measured again before they are listed."""
        lab = self.lab
        self.session.noticed.emit("info", f"Measuring {path.name} again…")

        def work():
            if evidence.packaged(path):
                return evidence.bring(lab.root, lab.environments, path)[::-1]
            made = lab.import_policy(path)
            text = f"{made.exact} of {made.episodes} episodes repeated exactly"
            if made.equivalent:
                text += f", {made.equivalent} within tolerance on another build"
            return text if made.confirmed else f"{text}, so only the results measured here count", made.record

        def done(found):
            self.session.noticed.emit("info", f"Imported {found[1].name}. {found[0]}.")
            self.reload()
            self.changed.emit()

        self._work("Import", work, done, self.pool)

    def prune(self, model, keep):
        """Delete versions that nothing refers to."""
        lab = self.lab

        def done(gone):
            self.session.noticed.emit("info", f"Deleted {len(gone)} versions." if gone else "No version can be deleted.")
            self.reload()

        self._work("Clean up", lambda: lab.prune(model, keep), done, self.pool)

    # ---- Play ----

    def bindings(self, task=None):
        """Keys of the chosen task, or of one named by its key."""
        if self.lab is None or task is None and self.current is None:
            return None
        return self.lab.game.bindings(task or task_key(self.current))

    def bind(self, bindings):
        ok = self.guard("Keys", lambda: (self.lab.game.bind(bindings), True))
        self.changed.emit()
        return ok is not None

    def start_round(self, seed, driver, policy=None, speed=None):
        if self.unplayable():
            return None
        self.end_round()
        self.round = Round(self, self.current, seed, driver, policy, speed or SPEEDS.get(self.task, 1.0))
        self.round.changed.connect(self._round_changed)
        self.played.emit()
        return self.round

    def _round_changed(self):
        now = self.round
        if now is not None and now.state == "finished" and self._seen.get("round") is not now:
            self._seen["round"] = now
            self.reload()
        self.played.emit()

    def end_round(self):
        if self.round is not None:
            old, self.round = self.round, None
            old.close()
            old.deleteLater()
            self.played.emit()


__all__ = ["Recording", "Round", "SPEEDS", "Studio", "TITLES", "View"]
