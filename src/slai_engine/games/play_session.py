"""One playable round in its own native world.

Actions come from bound keys, a saved policy, the reference controller or an accepted
proposal. All of them pass the same check before the world moves.
"""

from collections import Counter
from dataclasses import dataclass
from uuid import uuid4

from ..api.contracts.requests import Case, Lane, Study
from ..domain.contracts.behavior import Played
from ..domain.contracts.environment import Observed, Result
from ..simulation.tasks import make
from ..training.dataset import verify
from ..training.environment_adapter import checked, score
from ..utils.engine_errors import EngineError
from ..utils.engine_helpers import canonical_bytes, digest


@dataclass(frozen=True)
class Advice:
    """A predicted best action. Valid only for the exact state it was computed for."""

    action: int
    at: object
    request: str  # digest of the simulated cases
    session: object  # worker session that predicted it
    mask: tuple
    predictions: tuple  # (action, predicted score)
    origin: str = "SimulationAgent rollouts of every legal action, continued by the reference controller"


class Play:
    def __init__(self, parameters, seed, driver="player", job=None):
        if (driver == "policy") != (job is not None):
            raise EngineError("validation")
        self.parameters, self.driver, self.job = parameters, driver, job
        self.task = make(parameters)
        self.features = self.task.reset(seed)
        self.reward, self.advised = 0.0, 0
        self.episode, self.result = uuid4(), None
        self.decisions = Counter()  # proposed, rejected, executed
        self.used = set()

    @property
    def done(self):
        return self.task.done

    def turn(self, action=None):
        """Advance one decision. Without a key the player holds."""
        if self.driver == "player":
            return self.act(0 if action is None else action)
        if self.driver == "reference":
            return self.act(self.task.reference())
        return self.act(self._ask())

    def _ask(self):
        """The saved policy proposes, nothing is learned from the answer."""
        task = self.task
        lane = Lane(lane=0, episode=self.episode, mode="evaluate", sequence=task.decisions, result=self.result,
                    observed=Observed(at=task.instant(), features=self.features, mask=task.mask()))
        choice, = self.job.step([lane]).choices
        self.decisions["proposed"] += 1
        try:
            return checked(task, choice, (self.episode, task.decisions))
        except EngineError:
            self.decisions["rejected"] += 1
            raise

    def act(self, action):
        """Execute an action. An illegal one is refused and nothing moves."""
        task = self.task
        if task.done:
            raise EngineError("conflict")
        if not 0 <= action < len(task.mask()) or not task.mask()[action]:
            self.decisions["rejected"] += 1
            raise EngineError("permission")
        reward, _, terminated, truncated = task.step(action)
        self.decisions["executed"] += 1
        self.reward += reward
        self.features = task.observe()
        self.result = Result(action=action, reward=reward, terminated=terminated, truncated=truncated,
                             outcome=task.outcome)
        if task.done and self.job is not None:
            self.job.step([Lane(lane=0, episode=self.episode, mode="evaluate", sequence=task.decisions,
                                result=self.result,
                                observed=Observed(at=task.instant(), features=self.features, mask=task.mask()))])
        return self.result

    # ---- Proposals ----

    def question(self):
        """The simulation cases that rank every legal action from the present state."""
        task = self.task
        if task.done:
            raise EngineError("conflict")
        cases = tuple(Case(name=task.environment.actions[a].name, parameters=self.parameters, seed=task.seed,
                           actions=(*task.actions, a, *((-1,) if task.decisions + 1 < self.parameters.horizon else ())))
                      for a, legal in enumerate(task.mask()) if legal)
        return Study(op="simulation.study", schema_hash=task.environment.schema, cases=cases), task.instant(), task.mask()

    @staticmethod
    def advise(worker, question):
        """Ask the Simulation Agent. May run on any thread."""
        body, at, mask = question
        session = worker.session
        reply = worker.call(body)
        legal = [a for a, ok in enumerate(mask) if ok]
        if [r.name for r in reply.results] != [c.name for c in body.cases]:
            raise EngineError("transport")
        rows = tuple((a, r.score) for a, r in zip(legal, reply.results))
        best = max(rows, key=lambda x: (x[1].success, x[1].reward))
        return Advice(action=best[0], at=at, request=digest(canonical_bytes(body.model_dump(mode="json"))),
                      session=session, mask=mask, predictions=rows)

    def commit(self, advice, worker):
        """Accept a proposal once, if the world, its state, the mask and the worker are unchanged."""
        body, at, mask = self.question()
        if (advice.at != at or advice.mask != mask or advice.session != worker.session or advice.request in self.used
                or worker.process is None or worker.process.poll() is not None
                or advice.request != digest(canonical_bytes(body.model_dump(mode="json")))):
            self.decisions["rejected"] += 1
            raise EngineError("conflict")
        self.used.add(advice.request)
        self.advised += 1
        return self.act(advice.action)

    # ---- Result ----

    def finish(self):
        """The finished round, after repeating it to prove that it can be reproduced."""
        if not self.task.done:
            raise EngineError("conflict")
        final = score(self.task, self.reward)
        actions = tuple(self.task.actions)
        if not verify(self.parameters, self.task.seed, actions, final.digest):
            raise EngineError("native")
        return Played(driver=self.driver, parameters=self.parameters, actions=actions, advised=self.advised,
                      score=final, ended=self.task.outcome)
