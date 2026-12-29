"""Runs one experiment in the background with SLAI's agents."""

import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version as installed
from uuid import uuid4

from ..api.contracts.requests import Analysis, Case, Sampling, Study
from ..domain.contracts.environment import scenario_hash
from ..domain.contracts.experiment import Effect, Experiment, Group
from ..domain.contracts.training import Budget, TrainingSpec
from ..simulation.conditions import conditions
from ..simulation.tasks import environment_of
from ..training.dataset import build, packed, unpacked, verify
from ..training.environment_adapter import Lanes, LearningJob
from ..utils.engine_errors import EngineError, classify
from .evidence import Evidence
from .protocol import plan, seeds, wilson

log = logging.getLogger("sengine.experiments")
UNPROVED = "Some episodes could not be repeated exactly. Do not compare these results."
CODE = {"reference": -1, "random": -2}
BATCH = 24  # episodes of one request, so that a stop takes effect soon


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
    def __init__(self, lab, spec, name, *, changed=lambda: None, release=lambda: None):
        self.lab, self.spec, self.name, self.changed, self.release = lab, spec, name, changed, release
        self.id = uuid4()
        self.cells = plan(spec)
        self.status = Status(total=len(self.cells) * spec.episodes)
        self.environment = environment_of(spec.parameters)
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
            found = self._measure()
            end = dict(result=found, state="finished", message="" if found.verified else UNPROVED)
        except Cancelled:
            end = dict(state="stopped", message="Stopped. Nothing was recorded.")
        except BaseException as exc:
            failure = classify(exc)
            log.warning("experiment failed: %s", failure, exc_info=True)
            end = dict(state="failed", message=str(failure))
        if self.job is not None:
            try:
                self.job.stop()
            except EngineError as exc:
                log.warning("policy session end was not confirmed: %s", exc)
        self.release()
        self._report(**end)

    def _measure(self):
        began = time.monotonic()
        self.worker = self.lab.worker("simulation.study", self.spec.parameters)
        groups, episodes = [], []
        for cell in self.cells:
            self._gate()
            scores, tracks = self._policy(cell) if cell.controller == "policy" else self._agent(cell)
            if [s.seed for s in scores] != (episodes := episodes or [s.seed for s in scores]):
                raise EngineError("internal")  # groups may only be compared over the same episodes
            groups.append(self._group(cell, scores, tracks))
            self._report(groups=tuple(groups), done=len(groups) * self.spec.episodes)
        proved = all(g.verified == len(g.scores) for g in groups)
        # Differences between results that could not be repeated would be guesses.
        effects = self._effects(groups) if self.spec.kind == "sensitivity" and proved else ()
        record = Experiment(
            id=self.id, name=self.name, project=self.worker.scope.project,
            project_revision=self.worker.scope.revision, slai=self.worker.hello.commit,
            engine=self.environment.engine, created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            spec=self.spec, groups=tuple(groups), effects=effects, replay=unpacked(groups[0].tracks[0]),
            verified=proved, seconds=time.monotonic() - began, schema_hash=self.environment.schema,
            sengine=installed("sengine"), build=build())
        return Evidence(self.lab.root).save(record)

    def _agent(self, cell):
        """Episodes simulated by the Simulation Agent inside the worker."""
        code = (CODE[cell.controller],)
        out, wanted = [], list(seeds(self.spec))
        for part in (wanted[i:i + BATCH] for i in range(0, len(wanted), BATCH)):
            self._gate()
            if self.spec.kind == "random":
                body = Sampling(op="simulation.sample", schema_hash=self.environment.schema, samples=len(part), case=Case(
                    name=cell.controller, parameters=cell.parameters, seed=self.spec.seed + len(out), actions=code))
            else:
                body = Study(op="simulation.study", schema_hash=self.environment.schema, cases=tuple(
                    Case(name=f"{cell.controller} {s}", parameters=cell.parameters, seed=s, actions=code) for s in part))
            reply = self.worker.call(body)
            if len(reply.results) != len(part) or self.spec.kind != "random" and [
                    r.score.seed for r in reply.results] != part:
                raise EngineError("transport")
            out += reply.results
            self._report(done=len(self.status.groups) * self.spec.episodes + len(out))
        return [r.score for r in out], [r.track for r in out]

    def _policy(self, cell):
        """Greedy episodes of a saved policy. The Learning Agent answers, native worlds here execute."""
        wanted = self.spec.policy
        if self.job is None:
            learned = self.lab.registry.load(wanted.model, wanted.version)
            if learned.checkpoint.schema_hash != self.environment.schema:
                raise EngineError("validation")
            if learned.checkpoint.policy.parameter_hash != wanted.parameter_hash:
                raise EngineError("asset")
            spec = TrainingSpec(parameters=learned.spec.parameters, learner=learned.spec.learner, budget=Budget())
            self.job = LearningJob(self.lab.worker("learning.evaluate", spec.parameters), spec, wanted.model, "evaluate", wanted.version,
                                   policy=wanted.parameter_hash)
        if cell.parameters.horizon > self.job.spec.parameters.horizon:
            raise EngineError("validation")
        lanes = Lanes(cell.parameters, min(16, self.spec.episodes))
        batch = lanes.run(self.job, seeds(self.spec), "evaluate", self._gate)
        return batch.scores, [packed(a) for a in batch.actions]

    def _group(self, cell, scores, tracks):
        """Repeat every episode in this process, then summarise what was measured."""
        proved = sum(verify(cell.parameters, unpacked(t), s, self._gate) for t, s in zip(tracks, scores))
        wins = sum(s.success for s in scores)
        stats = self.worker.call(Analysis(op="simulation.analyse", kind="distribution",
                                          values=tuple(s.reward for s in scores))).summary
        return Group(label=cell.label, controller=cell.controller,
                     provider="LearningAgent" if cell.controller == "policy" else "SimulationAgent",
                     parameters=cell.parameters, scenario=scenario_hash(self.environment, cell.parameters),
                     conditions=conditions(cell.parameters), scores=tuple(scores), success=wins / len(scores),
                     success_interval=wilson(wins, len(scores)), tracks=tuple(tracks), verified=proved, reward=stats.mean,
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
