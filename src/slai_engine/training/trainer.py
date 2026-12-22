"""Training job lifecycle. One background thread owns the native worlds of a job."""

import logging
import platform
import threading
import time
from dataclasses import dataclass, field
from importlib.metadata import version as installed
from uuid import uuid4

from ..domain.contracts.environment import scenario_hash
from ..domain.contracts.training import Evaluation, VersionRecord
from ..simulation.tasks import TASKS
from ..utils.engine_errors import EngineError, classify
from .dataset import baseline
from .environment_adapter import Lanes, LearningJob
from .model_registry import Registry

log = logging.getLogger("sengine.training")

ACTIVE = ("starting", "running", "paused", "evaluating", "saving", "stopping")


class Cancelled(Exception):
    pass


@dataclass(frozen=True)
class Point:
    """Measured results of one training batch."""

    step: int
    episodes: int
    success: float
    reward: float
    distance: float
    collisions: float
    entropy: float | None
    gradient: float | None
    seconds: float


@dataclass
class Progress:
    """Snapshot for any observer. Replaced as a whole, never edited in place."""

    state: str = "starting"
    message: str = ""
    points: tuple = ()
    evaluations: tuple = ()  # (step, Evaluation)
    versions: tuple = ()
    policy: object = None
    best: str | None = None
    decisions: int = 0
    rejected: int = 0
    seconds: float = 0.0
    counts: dict = field(default_factory=dict)
    shown: tuple = ()  # (policy step, split, seed, actions) of the newest evaluation's first episode


class Trainer:
    """Trains one policy for one task inside its budget.

    Only `pause`, `resume`, `stop`, `save` and `rollback` may be called from other threads.
    """

    def __init__(self, lab, spec, name, *, model=None, version=None, changed=lambda: None):
        self.lab, self.spec, self.name = lab, spec, name
        self.model, self.version = model or uuid4(), version
        self.registry = Registry(lab.root)
        self.environment = TASKS[spec.parameters.task].environment
        self.scenario = scenario_hash(self.environment, spec.parameters)
        self.changed = changed
        self.progress = Progress()
        self.id = uuid4()
        self._free = threading.Event()
        self._free.set()
        self._stop = threading.Event()
        self._orders = []
        self._lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, name="sengine-training", daemon=True)

    def start(self):
        self.thread.start()
        return self

    # ---- Commands from any thread ----

    @property
    def active(self):
        return self.progress.state in ACTIVE

    @property
    def held(self):
        """Whether the operator asked for a pause."""
        return not self._free.is_set()

    def pause(self):
        self._free.clear()

    def resume(self):
        self._free.set()

    def stop(self):
        """Finish the current decision, save what was learned and end the job."""
        self._stop.set()
        self._free.set()

    def save(self):
        self._order(("save", None))

    def rollback(self, version):
        self._order(("rollback", version))

    def _order(self, order):
        with self._lock:
            if not self.active:
                raise EngineError("conflict")
            self._orders.append(order)

    def join(self, timeout=None):
        self.thread.join(timeout)
        return not self.thread.is_alive()

    # ---- Job thread ----

    def _report(self, **values):
        now = self.progress
        self.progress = Progress(**{**now.__dict__, "seconds": time.monotonic() - self.began, **values})
        self.changed()

    def _gate(self):
        """Between two decisions: honour pause and stop."""
        if not self._free.is_set():
            state = self.progress.state
            self._report(state="paused")
            while not self._free.wait(0.2):
                pass
            self._report(state=state)
        if self._stop.is_set():
            raise Cancelled

    def _run(self):
        self.began = time.monotonic()
        self.job = None
        try:
            self._train()
        except Cancelled:
            self._report(state="stopped", message="Stopped before the final evaluation.")
        except BaseException as exc:
            failure = classify(exc)
            log.warning("training failed: %s", failure, exc_info=True)
            self._report(state="failed", message=str(failure))
        finally:
            self._close()

    def _close(self):
        job, self.job = self.job, None
        if job is not None:
            try:
                job.stop()
            except EngineError as exc:
                # The grant expires on its own when the worker is gone.
                log.warning("job end was not confirmed: %s", exc)
        self.changed()

    def _train(self):
        budget = self.spec.budget
        worker = self.lab.worker("learning.train")
        self.job = LearningJob(worker, self.spec, self.model, "train", self.version)
        self.lanes = Lanes(self.spec.parameters, budget.lanes)
        first = self.first = self.job.policy.step
        self.restored = self.version
        self._report(state="running", policy=self.job.policy, versions=self.job.checkpoints)
        self.baselines = ()
        stopped = "budget"
        try:
            self._report(state="evaluating")
            self.baselines = tuple(
                baseline(self.spec.parameters, name, "fixed", self.spec.evaluation("fixed"), self._gate)
                for name in ("random", "reference"))
            self._report(evaluations=tuple((first, e) for e in self.baselines))
            self._judge()
            for number in range(budget.updates):
                self._obey()
                if time.monotonic() - self.began > budget.minutes * 60:
                    stopped = "time"
                    break
                self._report(state="running")
                self._batch()
                every = budget.evaluate_every
                if every and (number + 1) % every == 0 and number + 1 < budget.updates:
                    self._judge()
        except Cancelled:
            stopped = "user"
            self.job.abort()
        self._finish(stopped)

    def _batch(self):
        """One batch of episodes under one policy, answered by one update."""
        count = self.spec.budget.lanes
        before = self.job.policy
        batch = self.lanes.run(self.job, self.spec.seeds(before.episodes, count), "train", self._gate)
        if len(batch.updates) != 1:
            raise EngineError("internal")
        update = batch.updates[0]
        if not update.applied and update.reason != "zero_gradient" or update.before != before.parameter_hash \
                or update.after != self.job.policy.parameter_hash or update.credited != update.transitions:
            raise EngineError("internal")
        n = len(batch.scores)
        point = Point(step=self.job.policy.step, episodes=self.job.policy.episodes,
                      success=sum(s.success for s in batch.scores) / n, reward=sum(s.reward for s in batch.scores) / n,
                      distance=sum(s.distance for s in batch.scores) / n,
                      collisions=sum(s.outcome == "collision" for s in batch.scores) / n, entropy=update.entropy,
                      gradient=update.gradient, seconds=time.monotonic() - self.began)
        self._report(points=(*self.progress.points, point), policy=self.job.policy,
                     decisions=self.lanes.counts.executed, rejected=self.lanes.counts.rejected)

    def evaluate(self, split):
        """Greedy episodes. The policy must be the same before and after."""
        before = self.job.policy
        batch = self.lanes.run(self.job, self.spec.evaluation(split), "evaluate", self._gate)
        if batch.updates or self.job.policy != before:
            raise EngineError("internal")
        self._report(shown=(before.step, split, batch.scores[0].seed, batch.actions[0]))
        return Evaluation(controller="policy", split=split, scenario=self.scenario, policy=before,
                          scores=tuple(batch.scores))

    def _judge(self):
        """Evaluate on the fixed seeds and save the version together with its evidence."""
        self._report(state="evaluating")
        found = self.evaluate("fixed")
        self._report(evaluations=(*self.progress.evaluations, (self.job.policy.step, found)))
        self._save((found, *self.baselines), "running")

    def _save(self, evaluations, stopped):
        self._report(state="saving")
        checkpoint = self.job.save()
        previous = self._recorded(checkpoint.version)
        if previous is not None:  # the same parameters again: keep what was measured before
            fresh = {(e.controller, e.split) for e in evaluations}
            evaluations = (*evaluations, *(e for e in previous.evaluations if (e.controller, e.split) not in fresh))
        record = VersionRecord(
            model=self.model, job=self.job.id, name=self.name, project=self.job.worker.scope.project,
            project_revision=self.job.worker.scope.revision, slai=self.job.worker.hello.commit,
            sengine=installed("sengine"), engine=self.environment.engine, python=platform.python_version(),
            spec=self.spec, scenario=self.scenario, checkpoint=checkpoint, restored_from=self.restored,
            evaluations=evaluations, seconds=time.monotonic() - self.began, stopped=stopped)
        self.registry.save(record)
        self._report(versions=self.job.checkpoints, best=self._best())
        return record

    def _recorded(self, version):
        try:
            return self.registry.records(self.model).load(version)
        except EngineError:
            return None

    def _best(self):
        best = self.registry.policy(self.model).best
        return best.checkpoint.version if best else None

    def _obey(self):
        with self._lock:
            orders, self._orders = self._orders, []
        for kind, version in orders:
            if kind == "save":
                self._judge()
            else:
                self._restore(version)

    def _restore(self, version):
        checkpoint = self.registry.records(self.model).load(version).checkpoint
        self.job.restore(checkpoint)
        self.restored = version
        self._report(policy=self.job.policy, message=f"Rolled back to {version}.")

    def _finish(self, stopped):
        """Select on the fixed seeds, then measure the selected version once on held-out seeds."""
        self._stop.clear()
        self._judge()
        chosen = self.registry.policy(self.model).best
        if chosen.checkpoint.policy.parameter_hash != self.job.policy.parameter_hash:
            self._restore(chosen.checkpoint.version)
        self._report(state="evaluating", message=f"Selected {chosen.checkpoint.version[:9]} on the fixed seeds.")
        seeds = self.spec.evaluation("held-out")
        found = (self.evaluate("held-out"),
                 *(baseline(self.spec.parameters, name, "held-out", seeds) for name in ("random", "reference")))
        self._report(evaluations=(*self.progress.evaluations, *((self.job.policy.step, e) for e in found)))
        record = self._recorded(chosen.checkpoint.version)
        kept = tuple(e for e in record.evaluations if e.split != "held-out")
        self.registry.save(record.model_copy(update={"evaluations": (*kept, *found), "stopped": stopped}))
        rejected = self.job.status().rejected
        self._report(state="stopped" if stopped == "user" else "finished", counts=rejected,
                     best=chosen.checkpoint.version, policy=self.job.policy)


__all__ = ["Point", "Progress", "Trainer"]
