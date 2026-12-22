"""Runs one experiment in the background with SLAI's agents."""

import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import uuid4

from ..api.contracts.requests import Analysis, Case, Sampling, Study
from ..domain.contracts.environment import scenario_hash
from ..domain.contracts.experiment import Effect, Experiment, Group
from ..domain.contracts.training import Budget, TrainingSpec
from ..simulation.tasks import TASKS
from ..training.dataset import verify
from ..training.environment_adapter import Lanes, LearningJob
from ..utils.engine_errors import EngineError, classify
from .evidence import Evidence
from .protocol import plan, seeds

log = logging.getLogger("sengine.experiments")
CODE = {"reference": -1, "random": -2}
NODES = 2400  # values that one reply may carry


class Cancelled(Exception):
    pass


@dataclass(frozen=True)
class Status:
    state: str = "running"
    done: int = 0
    total: int = 1
    groups: tuple = ()
    message: str = ""
    result: object = None


class Runner:
    def __init__(self, lab, spec, name, *, changed=lambda: None):
        self.lab, self.spec, self.name, self.changed = lab, spec, name, changed
        self.id = uuid4()
        self.cells = plan(spec)
        self.status = Status(total=len(self.cells) * spec.episodes)
        self.environment = TASKS[spec.parameters.task].environment
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="sengine-experiment", daemon=True)

    def start(self):
        self.thread.start()
        return self

    @property
    def active(self):
        return self.status.state == "running"

    def stop(self):
        self._stop.set()

    def join(self, timeout=None):
        self.thread.join(timeout)
        return not self.thread.is_alive()

    def _report(self, **values):
        self.status = Status(**{**self.status.__dict__, **values})
        self.changed()

    def _gate(self):
        if self._stop.is_set():
            raise Cancelled

    def _run(self):
        self.job = None
        try:
            self._report(result=self._measure(), state="finished")
        except Cancelled:
            self._report(state="stopped", message="Stopped. Nothing was recorded.")
        except BaseException as exc:
            failure = classify(exc)
            log.warning("experiment failed: %s", failure, exc_info=True)
            self._report(state="failed", message=str(failure))
        finally:
            if self.job is not None:
                try:
                    self.job.stop()
                except EngineError as exc:
                    log.warning("policy session end was not confirmed: %s", exc)

    def _measure(self):
        began = time.monotonic()
        self.worker = self.lab.worker("simulation.study")
        self.replay = None
        groups = []
        for cell in self.cells:
            self._gate()
            scores = self._policy(cell) if cell.controller == "policy" else self._agent(cell)
            groups.append(self._group(cell, scores))
            self._report(groups=tuple(groups), done=len(groups) * self.spec.episodes)
        effects = self._effects(groups) if self.spec.kind == "sensitivity" else ()
        first = groups[0]
        record = Experiment(
            id=self.id, name=self.name, project=self.worker.scope.project,
            project_revision=self.worker.scope.revision, slai=self.worker.hello.commit,
            engine=self.environment.engine, created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            spec=self.spec, groups=tuple(groups), effects=effects, replay=self.replay,
            verified=verify(first.parameters, first.scores[0].seed, self.replay, first.scores[0].digest),
            seconds=time.monotonic() - began)
        return Evidence(self.lab.root).save(record)

    def _agent(self, cell):
        """Episodes simulated by the Simulation Agent inside the worker."""
        code = (CODE[cell.controller],)
        if self.spec.kind == "random":
            reply = self.worker.call(Sampling(
                op="simulation.sample", schema_hash=self.environment.schema, samples=self.spec.episodes,
                case=Case(name=cell.controller, parameters=cell.parameters, seed=self.spec.seed, actions=code)))
            if self.replay is None:
                self.replay = reply.results[0].actions
            return [r.score for r in reply.results]
        out, wanted = [], list(seeds(self.spec))
        size = max(1, min(48, NODES // (cell.parameters.horizon + 30)))
        while wanted:
            self._gate()
            part, wanted = wanted[:size], wanted[size:]
            reply = self.worker.call(Study(op="simulation.study", schema_hash=self.environment.schema, cases=tuple(
                Case(name=f"{cell.controller} {s}", parameters=cell.parameters, seed=s, actions=code) for s in part)))
            if [r.score.seed for r in reply.results] != part:
                raise EngineError("transport")
            if self.replay is None:
                self.replay = reply.results[0].actions
            out += [r.score for r in reply.results]
            self._report(done=len(self.status.groups) * self.spec.episodes + len(out))
        return out

    def _policy(self, cell):
        """Greedy episodes of a saved policy. The Learning Agent answers, native worlds here execute."""
        wanted = self.spec.policy
        if self.job is None:
            learned = self.lab.registry.records(wanted.model).load(wanted.version)
            if learned.spec.parameters.task != self.spec.parameters.task:
                raise EngineError("validation")
            spec = TrainingSpec(parameters=learned.spec.parameters, learner=learned.spec.learner, budget=Budget())
            self.job = LearningJob(self.lab.worker("learning.evaluate"), spec, wanted.model, "evaluate", wanted.version)
            if self.job.policy.parameter_hash != wanted.parameter_hash:
                raise EngineError("asset")
        if cell.parameters.horizon > self.job.spec.parameters.horizon:
            raise EngineError("validation")
        lanes = Lanes(cell.parameters, min(16, self.spec.episodes))
        batch = lanes.run(self.job, seeds(self.spec), "evaluate", self._gate)
        if self.replay is None:
            self.replay = batch.actions[0]
        return batch.scores

    def _group(self, cell, scores):
        stats = self.worker.call(Analysis(op="simulation.analyse", kind="distribution",
                                          values=tuple(s.reward for s in scores))).summary
        return Group(label=cell.label, controller=cell.controller,
                     provider="LearningAgent" if cell.controller == "policy" else "SimulationAgent",
                     parameters=cell.parameters, scenario=scenario_hash(self.environment, cell.parameters),
                     scores=tuple(scores), success=sum(s.success for s in scores) / len(scores), reward=stats.mean,
                     interval=(stats.low, stats.high), distance=sum(s.distance for s in scores) / len(scores))

    def _effects(self, groups):
        out = []
        for controller in self.spec.controllers:
            rows = [(c, g) for c, g in zip(self.cells, groups) if c.controller == controller]
            base, changed = rows[0][1], rows[1:]
            reply = self.worker.call(Analysis(
                op="simulation.analyse", kind="effects", values=(base.reward, *(g.reward for _, g in changed)),
                names=tuple(c.parameter for c, _ in changed), deltas=tuple(c.delta for c, _ in changed)))
            out += [Effect(controller=controller, parameter=c.parameter, delta=c.delta, effect=reply.effects[c.parameter])
                    for c, _ in changed]
        return tuple(out)
