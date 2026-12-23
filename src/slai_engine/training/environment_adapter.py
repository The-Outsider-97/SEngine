"""Connects native worlds to one governed learning job of the SLAI worker.

The worker proposes, this side executes. A proposal is executed once, only in the world and
at the tick it was made for, and only if it is still legal there.
"""

import math
import time
from dataclasses import dataclass, field
from uuid import uuid4

from .._native import Conflict
from ..api.contracts.requests import (
    Lane, LearningRestore, LearningSave, LearningStart, LearningStatus, LearningStep,
)
from ..domain.contracts.environment import Observed, Result
from ..domain.contracts.training import Score
from ..simulation.tasks import environment_of, make
from ..utils.engine_errors import EngineError
from ..utils.engine_helpers import canonical_bytes, digest

RENEW_SECONDS = 60


class LearningJob:
    """The caller's end of one authorised job. It renews its grant before that expires."""

    def __init__(self, worker, spec, model, purpose, version=None, policy=None, origin=None,
                 release=lambda: None):
        """`policy` is the parameter hash that `version` must have. The worker refuses anything else."""
        self.worker, self.spec, self.model, self.purpose = worker, spec, model, purpose
        self.id, self.version = uuid4(), version
        self.schema = environment_of(spec.parameters).schema
        self.turn, self.release = 0, release
        self.checkpoints = ()
        self.authorise(version, policy, origin)

    def authorise(self, version=None, policy=None, origin=None, renew=False):
        """Ask Governance again. The answer replaces the grant of this job."""
        body = LearningStart(op="learning.start", model=self.model, job=self.id, purpose=self.purpose, spec=self.spec,
                             digest=digest(canonical_bytes(self.spec.model_dump(mode="json"))),
                             schema_hash=self.schema, version=version, policy=policy, origin=origin,
                             renew=renew)
        reply = self.worker.call(body)
        self.grant, self.expires, self.algorithm = reply.grant, reply.expires, reply.algorithm
        self.policy, self.checkpoints = reply.policy, reply.checkpoints
        return reply

    def renew(self):
        if self.expires - time.time() < RENEW_SECONDS:
            self.authorise(renew=True)

    def step(self, lanes):
        self.renew()
        reply = self.worker.call(LearningStep(op="learning.step", job=self.id, grant=self.grant, turn=self.turn + 1,
                                              lanes=tuple(lanes)))
        if reply.job != self.id or reply.turn != self.turn + 1:
            raise EngineError("transport")
        self.turn, self.policy = reply.turn, reply.policy
        return reply

    def save(self):
        self.renew()
        reply = self.worker.call(LearningSave(op="learning.checkpoint", job=self.id, grant=self.grant,
                                              policy=self.policy.parameter_hash))
        self.checkpoints = (*(c for c in self.checkpoints if c.version != reply.checkpoint.version), reply.checkpoint)
        return reply.checkpoint

    def restore(self, checkpoint):
        self.renew()
        self.worker.call(LearningRestore(op="learning.restore", job=self.id, grant=self.grant,
                                         version=checkpoint.version, policy=checkpoint.policy.parameter_hash))
        self.policy = checkpoint.policy

    def _status(self, op):
        reply = self.worker.call(LearningStatus(op=op, job=self.id, grant=self.grant))
        self.policy, self.checkpoints = reply.policy, reply.checkpoints
        return reply

    def status(self):
        self.renew()
        return self._status("learning.status")

    def abort(self):
        """Discard unfinished episodes on the worker."""
        self.renew()
        return self._status("learning.abort")

    def stop(self):
        """End the job and revoke its grant."""
        try:
            self.renew()
            return self._status("learning.stop")
        finally:
            self.release()


def checked(task, choice, live):
    """A proposal that still belongs to this world, tick and episode, or an error."""
    if (choice.episode, choice.sequence) != live or choice.at != task.instant():
        raise EngineError("conflict")
    if choice.action >= len(task.environment.actions) or not task.mask()[choice.action]:
        raise EngineError("permission")
    return choice.action


@dataclass
class Counts:
    """What happened to the proposals of a job."""

    proposed: int = 0
    rejected: int = 0
    executed: int = 0


@dataclass
class Batch:
    scores: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    updates: list = field(default_factory=list)


class Lanes:
    """Parallel native worlds. They belong to the thread that created them."""

    def __init__(self, parameters, count):
        self.parameters = parameters
        self.tasks = [make(parameters) for _ in range(count)]
        self.counts = Counts()

    def run(self, job, seeds, mode, gate=lambda: None):
        """Finish one episode per seed. `gate` may block to pause, or raise to cancel."""
        seeds = list(seeds)
        out, live, pending, order = Batch(), {}, [], {}
        waiting = list(enumerate(seeds))[::-1]

        def open_episode(lane):
            place, seed = waiting.pop()
            features = self.tasks[lane].reset(seed)
            live[lane] = [uuid4(), 0, 0.0, place]
            pending.append(self._lane(lane, live[lane], mode, None, features))

        for lane in range(min(len(self.tasks), len(seeds))):
            open_episode(lane)
        while pending:
            gate()
            reply = job.step(pending)
            out.updates += reply.updates
            expected = {k: v for k, v in live.items() if k not in order}
            if {c.lane for c in reply.choices} != set(expected):
                raise EngineError("transport")
            pending = []
            for lane in list(order):
                del live[lane], order[lane]
                if waiting:
                    open_episode(lane)
            for choice in reply.choices:
                self.counts.proposed += 1
                task, state = self.tasks[choice.lane], live[choice.lane]
                try:
                    action = checked(task, choice, (state[0], state[1]))
                    reward, _, terminated, truncated = task.step(action, choice.at)
                except (EngineError, Conflict, ValueError):
                    self.counts.rejected += 1
                    raise
                self.counts.executed += 1
                state[1] += 1
                state[2] += reward
                result = Result(action=action, reward=reward, terminated=terminated, truncated=truncated,
                                outcome=task.outcome)
                pending.append(self._lane(choice.lane, state, mode, result, task.observe()))
                if task.done:
                    out.scores.append((state[3], score(task, state[2]), tuple(task.actions)))
                    order[choice.lane] = True
        rows = sorted(out.scores, key=lambda x: x[0])
        out.scores, out.actions = [r[1] for r in rows], [r[2] for r in rows]
        return out

    def _lane(self, lane, state, mode, result, features):
        task = self.tasks[lane]
        return Lane(lane=lane, episode=state[0], mode=mode, sequence=state[1], result=result,
                    observed=Observed(at=task.instant(), features=features, mask=task.mask()))


def score(task, reward):
    if not math.isfinite(reward):
        raise EngineError("native")
    return Score(seed=task.seed, outcome=task.outcome, success=task.success, reward=reward, decisions=task.decisions,
                 distance=task.distance, digest=task.digest(), trajectory=task.trajectory)
