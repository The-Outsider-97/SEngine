"""One playable round in its own native world.

Actions come from bound keys, a saved policy, the reference controller or an accepted
proposal. All of them pass the same check before the world moves.
"""

import time
from collections import Counter
from dataclasses import dataclass
from uuid import uuid4

from ..api.contracts.requests import Case, Control, Lane, Study
from ..domain.contracts.behavior import Played
from ..domain.contracts.environment import Observed, Result
from ..domain.contracts.experiment import PolicyVersion
from ..simulation.tasks import make
from ..training.dataset import verify
from ..training.environment_adapter import checked, score
from ..utils.engine_errors import EngineError
from ..utils.engine_helpers import canonical_bytes, digest


EXPIRES = 300.0  # seconds that a proposal can wait for the operator
LEDGER = 32  # proposals that one round remembers


@dataclass(frozen=True)
class Advice:
    """A predicted best action. Valid only for the exact state it was computed for.

    The round that asked keeps its own copy under `id`. Accepting compares every field with that
    copy, so an advice that was built or changed elsewhere is worth nothing.
    """

    action: int
    at: object
    request: str  # digest of the simulated cases
    session: object  # worker session that predicted it
    mask: tuple
    predictions: tuple  # (action, predicted score)
    id: object = None
    project: object = None
    scenario: str = ""
    response: str = ""  # digest of the agent's reply
    expires: float = 0.0  # monotonic clock of this process
    origin: str = "SimulationAgent rollouts of every legal action, continued by the reference controller"


class Play:
    def __init__(self, parameters, seed, driver="player", job=None):
        if (driver == "policy") != (job is not None):
            raise EngineError("validation")
        self.parameters, self.driver, self.job = parameters, driver, job
        self.task = make(parameters)
        self.features = self.task.reset(seed)
        self.reward, self.advised = 0.0, 0
        self.episode, self.since, self.result = uuid4(), 0, None  # `since`: the decision at which the policy began
        self.decisions = Counter()  # proposed, rejected, executed
        self.issued = {}  # proposals of this round that were neither used nor withdrawn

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
        task, turn = self.task, self.task.decisions - self.since
        lane = Lane(lane=0, episode=self.episode, mode="evaluate", sequence=turn, result=self.result,
                    observed=Observed(at=task.instant(), features=self.features, mask=task.mask()))
        choice, = self.job.step([lane]).choices
        self.decisions["proposed"] += 1
        try:
            return checked(task, choice, (self.episode, turn))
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
            self.job.step([Lane(lane=0, episode=self.episode, mode="evaluate", sequence=task.decisions - self.since,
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

    def ask(self, worker):
        """Ask the Simulation Agent and enter its proposal in the ledger of this round.

        Only a player can accept one. A policy round measures the policy, so nobody else may act in it.
        """
        if self.driver != "player":
            raise EngineError("conflict", reason="not_player")
        body, at, mask = self.question()
        session = worker.session
        reply = worker.call(body)
        legal = [a for a, ok in enumerate(mask) if ok]
        if [r.name for r in reply.results] != [c.name for c in body.cases]:
            raise EngineError("transport")
        rows = tuple((a, r.score) for a, r in zip(legal, reply.results))
        best = max(rows, key=lambda x: (x[1].success, x[1].reward))
        advice = Advice(
            action=best[0], at=at, request=fingerprint(body), session=session, mask=mask, predictions=rows, id=uuid4(),
            project=worker.scope.project, scenario=self.task.scenario, response=fingerprint(reply),
            expires=time.monotonic() + EXPIRES)
        for old in list(self.issued)[:max(0, len(self.issued) - LEDGER + 1)]:
            del self.issued[old]
        self.issued[advice.id] = advice
        return advice

    def commit(self, advice, worker):
        """Accept a proposal once, if it is the issued one and nothing it depends on has changed.

        Governance is asked again directly before the effect. A refused proposal moves nothing.
        """
        issued = self.issued.get(getattr(advice, "id", None))
        body, at, mask = self.question()
        if (issued is None or type(advice) is not Advice or advice != issued or time.monotonic() > issued.expires
                or issued.at != at or issued.mask != mask or issued.scenario != self.task.scenario
                or issued.request != fingerprint(body) or issued.session != worker.session
                or issued.project != worker.scope.project
                or worker.process is None or worker.process.poll() is not None):
            self.decisions["rejected"] += 1
            raise EngineError("conflict", reason="proposal")
        worker.call(Control(op="health"))  # refuses when Governance no longer enforces
        if worker.session != issued.session:
            raise EngineError("conflict", reason="proposal")
        if self.issued.pop(issued.id, None) is None:  # another caller was faster
            raise EngineError("conflict", reason="proposal")
        result = self.act(issued.action)
        self.advised += 1
        self.issued.clear()  # they were made for the state before
        return result

    # ---- Result ----

    def finish(self):
        """The finished round, after repeating it to prove that it can be reproduced."""
        if not self.task.done:
            raise EngineError("conflict")
        final = score(self.task, self.reward)
        actions = tuple(self.task.actions)
        if not verify(self.parameters, actions, final):
            raise EngineError("native")
        return Played(driver=self.driver, parameters=self.parameters, actions=actions, advised=self.advised,
                      score=final, ended=self.task.outcome, policy=self.job and PolicyVersion(
                          model=self.job.model, version=self.job.version,
                          parameter_hash=self.job.policy.parameter_hash))


def fingerprint(body):
    return digest(canonical_bytes(body.model_dump(mode="json")))
