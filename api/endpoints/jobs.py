"""The lab of an open project: training, experiments and played policies.

The editor, the command line and Python callers use this one object, so all of them see the
same jobs. It owns a separate SLAI worker process that starts with the first job.
"""

import threading
from uuid import uuid4

from ...domain.contracts.training import Budget, TrainingSpec
from ...experiments.evidence import Evidence
from ...experiments.runner import Runner
from ...games.game_project import GameProject
from ...integrations.slai.client import State
from ...projects.environments import Environments
from ...simulation.tasks import environment_of
from ...training.environment_adapter import LearningJob
from ...training import portable
from ...training.model_registry import Registry
from ...training.trainer import Trainer
from ...utils.engine_errors import EngineError
from ..contracts.requests import PIECE, EnvironmentPart, Open


POLICIES = 3  # policy sessions beside one job. The worker holds four learning sessions in all.
QUESTIONS = 2


class Ticket:
    """Permission to use the lab. It is given back once, whoever ends the work first."""

    def __init__(self, lab, kind):
        self.lab, self.kind = lab, kind

    def release(self):
        with self.lab._admission:
            self.lab._tickets.discard(self)


class Lab:
    def __init__(self, project, make_worker, training=False, lanes=48):
        """`make_worker(training)` returns a stopped lab worker. Training stays off until it is allowed."""
        self.lanes = lanes
        self._admission = threading.Lock()
        self._tickets = set()
        self.project, self.root = project, project.root
        self.make_worker, self.training = make_worker, training is True
        self.environments = Environments(self.root)
        self._sent = (None, set())  # worker session and the environments it has
        self.registry = Registry(self.root, project.manifest.project)
        self.evidence = Evidence(self.root)
        self.game = GameProject(self.root, project.manifest.project)
        self.trainer = self.runner = self._worker = None
        self.closed = False
        self._lock = threading.Lock()
        self._closing = threading.Lock()

    # ---- Admission ----

    def admit(self, kind):
        """Decide and register in one step, so two callers can never both get the last place."""
        with self._admission:
            if self.closed:
                raise EngineError("cancel")
            held = [t.kind for t in self._tickets]
            if (kind in ("training", "experiment") and {"training", "experiment"} & set(held)
                    or kind == "policy" and held.count(kind) >= POLICIES
                    or kind == "question" and held.count(kind) >= QUESTIONS):
                raise EngineError("conflict", reason="lab_busy")
            ticket = Ticket(self, kind)
            self._tickets.add(ticket)
            return ticket

    @property
    def running(self):
        """Kinds of the admitted work, for status displays."""
        with self._admission:
            return sorted(t.kind for t in self._tickets)

    def busy(self):
        return bool({"training", "experiment"} & set(self.running))

    # ---- Worker ----

    def worker(self, capability, parameters=None):
        """The running lab worker, if it can prove `capability`. A failed one is replaced here only.

        With `parameters` it also has the environment that they belong to.
        """
        with self._lock:
            if self.closed:
                raise EngineError("cancel")
            worker = self._worker
            if (worker is None or worker.state not in (State.READY, State.DEGRADED) or worker.process.poll() is not None
                    or worker.training != self.training):
                if worker is not None:
                    worker.stop()
                worker = self._worker = self.make_worker(self.training)
                worker.start()
            if worker.report.capabilities[capability].status == "deferred":
                name = "learning.evaluate" if capability == "learning.train" else capability
                worker.call(Open(op="capability.open", capability=name))
        report = worker.report
        if report is None or report.capabilities[capability].status != "ready":
            raise EngineError("capability")
        if parameters is not None and parameters.task == "authored":
            with self._lock:
                self._provide(worker, self.environments.get(parameters.environment))
        return worker

    def keep(self, compiled):
        """Store a frozen environment before a job refers to it. Unused ones make room when the store is full."""
        try:
            return self.environments.keep(compiled)
        except EngineError as exc:
            if exc.reason != "environment_quota":
                raise
        used = {r.parameters for r in self.game.game.rounds}
        used |= {v.spec.parameters for p in self.registry.policies() for v in p.versions}
        used |= {g.parameters for e in self.evidence.all()[0] for g in e.groups}
        self.environments.tidy({p.environment for p in used if p.task == "authored"})
        return self.environments.keep(compiled)

    def _provide(self, worker, compiled):
        """Send a frozen environment once for each worker process."""
        session, sent = self._sent
        if session != worker.session:
            sent = set()
            self._sent = (worker.session, sent)
        if compiled.key in sent:
            return
        text = compiled.data.decode("ascii")
        pieces = [text[i:i + PIECE] for i in range(0, len(text), PIECE)]
        for i, piece in enumerate(pieces):
            reply = worker.call(EnvironmentPart(op="environment.load", key=compiled.key, index=i, count=len(pieces),
                                                text=piece))
            if reply.key != compiled.key:
                raise EngineError("transport")
            if reply.ready:
                sent.add(compiled.key)
                return
        raise EngineError("transport")

    @property
    def process(self):
        """The present worker for status displays, or None before the first job."""
        return self._worker

    def capabilities(self):
        """What the running worker proved, or None before the first job."""
        worker = self._worker
        return dict(worker.report.capabilities) if worker is not None and worker.report is not None else None

    def why(self, capability):
        """The exact reason why a capability is missing."""
        found = (self.capabilities() or {}).get(capability)
        return found.reason if found is not None and found.status != "ready" else None

    def allow_training(self, on):
        """The operator's switch. The worker process is replaced, because its rights are fixed."""
        with self._admission:
            if self._tickets:  # a session of the present process would end without a word
                raise EngineError("conflict", reason="lab_busy")
            self.training = on is True

    # ---- Jobs ----

    def train(self, spec, name, *, model=None, version=None, changed=lambda: None):
        """Start one training job. `model` and `version` continue a saved policy.

        In the scenario it was trained in, the policy itself continues. In another scenario of the
        same environment its weights start a new policy, so results never mix.
        """
        if not self.training:
            raise EngineError("permission", reason="training_disabled")
        if spec.budget.lanes > self.lanes:
            raise EngineError("configuration", reason="lane_limit", fields=("lanes",))
        if (model is None) != (version is None):
            raise EngineError("validation")
        saved = self.registry.load(model, version) if model is not None else None
        if saved is not None and saved.checkpoint.schema_hash != environment_of(spec.parameters).schema:
            raise EngineError("validation")
        ticket = self.admit("training")
        try:
            self.trainer = Trainer(self, spec, name, saved=saved, changed=changed, release=ticket.release)
            return self.trainer.start()
        except BaseException:
            ticket.release()
            raise

    def experiment(self, spec, name, *, changed=lambda: None):
        ticket = self.admit("experiment")
        try:
            self.runner = Runner(self, spec, name, changed=changed, release=ticket.release)
            return self.runner.start()
        except BaseException:
            ticket.release()
            raise

    def policy(self, model, version):
        """A session in which a saved version answers. It cannot learn."""
        saved = self.registry.load(model, version)
        spec = TrainingSpec(parameters=saved.spec.parameters, learner=saved.spec.learner, budget=Budget())
        ticket = self.admit("policy")
        try:
            return LearningJob(self.worker("learning.evaluate", spec.parameters), spec, model, "evaluate", version,
                               policy=saved.checkpoint.policy.parameter_hash, release=ticket.release)
        except BaseException:
            ticket.release()
            raise

    def advise(self, play):
        """Simulate every legal action of a round and issue the best one as a proposal."""
        ticket = self.admit("question")
        try:
            return play.ask(self.worker("simulation.study", play.parameters))
        finally:
            ticket.release()

    def _alone(self, work):
        """Run something that must not meet a job, on the calling thread."""
        if not self.training:
            raise EngineError("permission", reason="training_disabled")
        ticket = self.admit("training")
        try:
            return work()
        finally:
            ticket.release()

    def export_policy(self, model, version, path):
        """Write a portable package of one version."""
        ticket = self.admit("question")
        try:
            return portable.export(self, model, version, path)
        finally:
            ticket.release()

    def import_policy(self, path, name=None):
        """Add a package as a new policy. Its results are measured again before it is listed."""
        return self._alone(lambda: portable.bring(self, path, name))

    def prune(self, model, keep=8):
        """Delete versions of a policy that nothing refers to. Returns their names."""
        return self._alone(lambda: portable.prune(self, model, keep))

    def close(self, timeout=20):
        """Stop jobs, then the worker. Unsaved learning is lost, saved versions stay.

        A second caller waits for the first, so the worker is gone whenever this returns.
        """
        with self._closing:
            with self._admission:
                self.closed = True
            busy = [job for job in (self.trainer, self.runner) if job is not None and job.active]
            for job in busy:
                job.stop()
            starting = self._worker
            if starting is not None and busy:
                starting.cancel()  # do not wait for a start or an answer that a job is waiting for
            with self._lock:
                worker, self._worker = self._worker, None
            if worker is not None and worker is not starting and busy:
                worker.cancel()
            done = all(job.join(timeout) for job in (self.trainer, self.runner) if job is not None)
            if worker is not None:
                worker.stop()
            return done

