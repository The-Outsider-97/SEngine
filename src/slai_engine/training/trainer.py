"""Training job lifecycle. One background thread owns the native worlds of a job."""

import logging
import platform
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib.metadata import version as installed
from uuid import uuid4

from ..api.contracts.requests import Weights
from ..domain.contracts.environment import scenario_hash
from ..domain.contracts.training import MANUAL_SAVES, Checkpoint, Evaluation, Origin, VersionRecord
from ..simulation.conditions import conditions
from ..simulation.tasks import environment_of
from ..utils.engine_errors import EngineError, classify
from .dataset import baseline, build, verify
from .environment_adapter import Lanes, LearningJob
from .model_registry import extended

log = logging.getLogger("sengine.training")

# The other states are final: finished, stopped, timed-out and failed.
ACTIVE = ("starting", "running", "paused", "evaluating", "saving", "stopping")


class Cancelled(Exception):
    pass


class TimeUp(Exception):
    pass


class Clock:
    """Active time of a job. Pauses do not count."""

    def __init__(self, now=time.monotonic):
        self.now, self.began, self.idle, self.since = now, now(), 0.0, None

    @property
    def active(self):
        return (self.now() if self.since is None else self.since) - self.began - self.idle

    @contextmanager
    def paused(self):
        self.since = self.now()
        try:
            yield
        finally:
            self.idle += self.now() - self.since
            self.since = None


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

    def __init__(self, lab, spec, name, *, saved=None, changed=lambda: None, release=lambda: None):
        """`saved` is the version to continue. In another scenario its weights start a new policy instead."""
        self.lab, self.spec, self.name, self.release = lab, spec, name, release
        self.registry = lab.registry
        self.environment = environment_of(spec.parameters)
        self.model, self.version, self.policy, self.origin, self.weights = uuid4(), None, None, None, None
        self.trained = ()  # the episodes behind the present weights, None when their record does not say
        self.scenario = scenario_hash(self.environment, spec.parameters)
        if saved is not None:
            version, policy = saved.checkpoint.version, saved.checkpoint.policy.parameter_hash
            self.trained = saved.trained if saved.trained is not None or saved.checkpoint.policy.episodes else ()
            if saved.scenario == self.scenario:
                self.model, self.version, self.policy, self.origin = saved.model, version, policy, saved.origin
            else:
                self.origin = Origin(project=saved.project, model=saved.model, version=version, scenario=saved.scenario)
                self.weights = Weights(model=saved.model, version=version, policy=policy)
        self.changed = changed
        self.progress = Progress()
        self.id = uuid4()
        self._free = threading.Event()
        self._free.set()
        self._stop = threading.Event()
        self._orders, self.saves = [], 0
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
        """Evaluate and save after the present batch. A job accepts `MANUAL_SAVES` of these."""
        self._order(("save", None))

    def rollback(self, version):
        self._order(("rollback", version))

    def _order(self, order):
        with self._lock:
            if not self.active:
                raise EngineError("conflict")
            if order[0] == "save":
                if self.saves >= MANUAL_SAVES:
                    raise EngineError("conflict")
                self.saves += 1
            self._orders.append(order)

    def join(self, timeout=None):
        self.thread.join(timeout)
        return not self.thread.is_alive()

    # ---- Job thread ----

    def _report(self, **values):
        now = self.progress
        self.progress = Progress(**{**now.__dict__, "seconds": self.clock.active, **values})
        self.changed()

    def _gate(self):
        """Between two decisions: honour pause, stop and the deadline of the present phase."""
        if not self._free.is_set():
            state = self.progress.state
            self._report(state="paused")
            with self.clock.paused():
                while not self._free.wait(0.2):
                    pass
            self._report(state=state)
        if self._stop.is_set():
            raise Cancelled
        if self.clock.active > self.deadline:
            raise TimeUp

    def _run(self):
        self.clock = Clock()
        self.job = None
        try:
            end = self._train()
        except Cancelled:
            end = dict(state="stopped", message="Stopped before the final evaluation. Saved versions are kept.")
        except TimeUp:
            end = dict(state="timed-out", message="Time ran out during the final evaluation. Saved versions are kept.")
        except BaseException as exc:
            failure = classify(exc)
            log.warning("training failed: %s", failure, exc_info=True)
            end = dict(state="failed", message=str(failure))
        self._close()
        self._report(**end)

    def _close(self):
        job, self.job = self.job, None
        if job is not None:
            try:
                job.stop()
            except EngineError as exc:
                # The grant expires on its own when the worker is gone.
                log.warning("job end was not confirmed: %s", exc)
        self.lanes = None
        self.release()

    def _train(self):
        budget = self.spec.budget
        self.deadline = budget.minutes * 60
        worker = self.lab.worker("learning.train", self.spec.parameters)
        self.registry.reconcile(worker)
        self.job = LearningJob(worker, self.spec, self.model, "train", self.version, policy=self.policy,
                               origin=self.weights)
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
                self._report(state="running")
                self._batch()
                every = budget.evaluate_every
                if every and (number + 1) % every == 0 and number + 1 < budget.updates:
                    self._judge()
        except Cancelled:
            stopped = "user"
            self.job.abort()
        except TimeUp:
            stopped = "time"
            self.job.abort()
        return self._finish(stopped)

    def _batch(self):
        """One batch of episodes under one policy, answered by one update."""
        count = self.spec.budget.lanes
        before = self.job.policy
        seeds = self.spec.seeds(before.episodes, count)
        batch = self.lanes.run(self.job, seeds, "train", self._gate)
        if len(batch.updates) != 1:
            raise EngineError("internal")
        update = batch.updates[0]
        if not update.applied and update.reason != "zero_gradient" or update.before != before.parameter_hash \
                or update.after != self.job.policy.parameter_hash or update.credited != update.transitions:
            raise EngineError("internal")
        if self.trained is not None:
            self.trained = extended(self.trained, seeds)
        n = len(batch.scores)
        point = Point(step=self.job.policy.step, episodes=self.job.policy.episodes,
                      success=sum(s.success for s in batch.scores) / n, reward=sum(s.reward for s in batch.scores) / n,
                      distance=sum(s.distance for s in batch.scores) / n,
                      collisions=sum(s.outcome == "collision" for s in batch.scores) / n, entropy=update.entropy,
                      gradient=update.gradient, seconds=self.clock.active)
        self._report(points=(*self.progress.points, point), policy=self.job.policy,
                     decisions=self.lanes.counts.executed, rejected=self.lanes.counts.rejected)

    def evaluate(self, split, verified=False):
        """Greedy episodes. The policy must be the same before and after."""
        before = self.job.policy
        batch = self.lanes.run(self.job, self.spec.evaluation(split), "evaluate", self._gate)
        if batch.updates or self.job.policy != before:
            raise EngineError("internal")
        self._report(shown=(before.step, split, batch.scores[0].seed, batch.actions[0]))
        again = sum(verify(self.spec.parameters, a, s, self._gate) for a, s in zip(batch.actions, batch.scores)) \
            if verified else None
        return Evaluation(controller="policy", split=split, scenario=self.scenario, policy=before,
                          scores=tuple(batch.scores), verified=again)

    def _judge(self):
        """Evaluate on the fixed seeds and save the version together with its evidence."""
        self._report(state="evaluating")
        found = self.evaluate("fixed")
        self._report(evaluations=(*self.progress.evaluations, (self.job.policy.step, found)))
        self._save((found, *self.baselines), "running")

    def _save(self, evaluations, stopped):
        """Commit the weights, then their evidence. The intent lets a later start finish a broken save."""
        self._report(state="saving")
        policy = self.job.policy
        version = f"s{policy.step:08d}-{policy.state_hash[:12]}"
        previous = self._recorded(version)
        if previous is not None:  # the same parameters again: keep what was measured before
            fresh = {(e.controller, e.split) for e in evaluations}
            evaluations = (*evaluations, *(e for e in previous.evaluations if (e.controller, e.split) not in fresh))
        record = VersionRecord(
            model=self.model, job=self.job.id, name=self.name, project=self.job.worker.scope.project,
            project_revision=self.job.worker.scope.revision, slai=self.job.worker.hello.commit,
            sengine=installed("sengine"), engine=self.environment.engine, python=platform.python_version(),
            build=build(), spec=self.spec, scenario=self.scenario, restored_from=self.restored, origin=self.origin,
            trained=self.trained, conditions=conditions(self.spec.parameters), checkpoint=Checkpoint(version=version, checkpoint="pending", policy=policy, created="",
                                  schema_hash=self.job.schema),
            evaluations=evaluations, seconds=self.clock.active, stopped=stopped)
        self.registry.intend(record)
        checkpoint = self.job.save()
        if checkpoint.version != version or checkpoint.policy != policy:
            raise EngineError("asset")
        record = self.registry.settle(record.model_copy(update={"checkpoint": checkpoint}))
        self._report(versions=self.job.checkpoints, best=self._best())
        return record

    def _recorded(self, version):
        """Earlier evidence for this version, if it was measured in the present scenario."""
        try:
            record = self.registry.load(self.model, version)
        except EngineError:
            return None
        return record if record.scenario == self.scenario else None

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
        saved = self.registry.load(self.model, version)
        self.job.restore(saved.checkpoint)
        self.trained = saved.trained if saved.trained is not None or saved.checkpoint.policy.episodes else ()
        self.restored = version
        self._report(policy=self.job.policy, message=f"Rolled back to {version}.")

    def _finish(self, stopped):
        """Select on the fixed seeds, then measure the selected version once on held-out seeds.

        This phase has its own allowance, so a job that used its time still ends with evidence.
        """
        self._stop.clear()
        self.deadline = self.clock.active + self.spec.budget.final_minutes * 60
        self._save((), stopped)  # what was learned is safe before anything else is measured
        self._judge()
        chosen = self.registry.policy(self.model).best
        if chosen.checkpoint.policy.parameter_hash != self.job.policy.parameter_hash:
            self._restore(chosen.checkpoint.version)
        self._report(state="evaluating", message=f"Selected {chosen.checkpoint.version[:9]} on the fixed seeds.")
        seeds = self.spec.evaluation("held-out")
        found = (self.evaluate("held-out", verified=True),
                 *(baseline(self.spec.parameters, name, "held-out", seeds, self._gate)
                   for name in ("random", "reference")))
        self._report(evaluations=(*self.progress.evaluations, *((self.job.policy.step, e) for e in found)))
        record = self._recorded(chosen.checkpoint.version)
        kept = tuple(e for e in record.evaluations if e.split != "held-out")
        self.registry.save(record.model_copy(update={"evaluations": (*kept, *found), "stopped": stopped}))
        rejected = self.job.status().rejected
        message = {"user": "Stopped. The best version was measured on unseen episodes.",
                   "time": "The time limit ended training early. The best version was measured on unseen episodes.",
                   "budget": self.progress.message}[stopped]
        return dict(state={"user": "stopped", "time": "timed-out", "budget": "finished"}[stopped], counts=rejected,
                    best=chosen.checkpoint.version, policy=self.job.policy, message=message)


__all__ = ["Clock", "Point", "Progress", "Trainer"]
