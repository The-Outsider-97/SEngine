"""One episode played by a bounded chain of skills: who acts, until when, and what must be true to hand over.

A skill is a controller that exists already, namely a saved policy, the rule-based reference or holding
still. Every action takes the way of a normal round: SLAI's governed learning job proposes, `checked`
compares the proposal with the present tick, and the environment refuses what is not legal. The chain only
decides who is asked. When something is wrong it stops before the next action, and says why.
"""

from collections.abc import Callable
from dataclasses import dataclass
from uuid import uuid4

from ..games.play_session import Play
from ..projects.persistence import head
from ..training.dataset import verify
from ..training.environment_adapter import score
from ..utils.engine_errors import EngineError

CALM = 3  # decisions in a row that count as standing still


@dataclass(frozen=True)
class Skill:
    """Ends when event `until` of the environment has happened, or once every joint is `still`, or with the episode."""

    name: str
    driver: str  # "policy", "reference" or "hold"
    decisions: int  # the most it may take
    until: int | None = None
    still: float | None = None  # rad/s or m/s
    needs: tuple = ()  # events that must have happened before it may begin
    calm: float | None = None  # the largest joint speed at which it may begin

    def __post_init__(self):
        if self.driver not in ("policy", "reference", "hold") or self.decisions < 1 or (
                self.until is not None and self.still is not None):
            raise EngineError("validation")


@dataclass(frozen=True)
class Part:
    """What one skill did."""

    skill: str
    first: int  # decision
    decisions: int
    ended: str


@dataclass(frozen=True)
class Outcome:
    """`reason` is the ending of the episode, or why the chain stopped before it."""

    reason: str
    parts: tuple
    score: object = None  # of a finished episode, which was repeated bit for bit
    actions: tuple = ()

    @property
    def success(self):
        return self.score is not None and self.score.success


def unchanged(project, compiled):
    """Whether the scene is still the revision that the environment was made from."""
    now = head(project.validate(), compiled.scene.document)
    return now is not None and now.reference.sha256 == compiled.scene.sha256


class Chain(Play):
    """`current` says whether the scene is unchanged, `stopped` whether the operator wants to stop."""

    def __init__(self, parameters, seed, skills, job=None, current: Callable = lambda: True,
                 stopped: Callable = lambda: False):
        super().__init__(parameters, seed)
        events = len(getattr(self.task, "plan").events) if parameters.task == "authored" else 0
        if not skills or any(s.driver == "policy" for s in skills) and job is None or any(
                not 0 <= e < events for s in skills for e in (*s.needs, *(() if s.until is None else (s.until,)))):
            raise EngineError("validation")
        self.skills, self.policy, self.current, self.stopped = tuple(skills), job, current, stopped

    def run(self):
        parts = []
        for skill in self.skills:
            if self.done:
                break
            first = self.task.decisions
            ended = self._skill(skill)
            parts.append(Part(skill.name, first, self.task.decisions - first, ended))
            if ended != "done":
                break
        if not self.done:
            return Outcome(ended if ended != "done" else "unfinished", tuple(parts), actions=tuple(self.task.actions))
        final, actions = score(self.task, self.reward), tuple(self.task.actions)
        if not verify(self.parameters, actions, final):
            raise EngineError("native")
        return Outcome(self.task.outcome, tuple(parts), final, actions)

    def _skill(self, skill):
        """Play one skill and say how it ended. "done" hands over to the next one."""
        happened = getattr(self.task, "happened", ())
        if not all(happened[e] for e in skill.needs) or skill.calm is not None and self.speed() > skill.calm:
            return "hand-off"
        self.job = self.policy if skill.driver == "policy" else None
        self.episode, self.since, self.result = uuid4(), self.task.decisions, None
        quiet, ended = 0, None
        try:
            for turn in range(skill.decisions + 1):
                quiet = quiet + 1 if skill.still is not None and self.speed() <= skill.still else 0
                if self.done:
                    ended = self.task.outcome
                elif skill.until is not None and self.task.happened[skill.until] or quiet >= CALM:
                    ended = "done"
                elif self.stopped():
                    ended = "cancelled"
                elif not self.current():
                    ended = "changed"
                elif turn == skill.decisions:
                    ended = "unreachable"
                if ended:
                    return ended
                self.act(self._ask() if self.job else self.task.reference() if skill.driver == "reference" else 0)
        except EngineError as exc:
            if exc.code not in ("permission", "conflict"):
                raise
            ended = "denied" if exc.code == "permission" else "stale"
            return ended
        finally:
            job, self.job = self.job, None
            if job is not None and not self.done and ended and ended != "denied":
                job.abort()  # the worker forgets the rest of this policy's part

    def speed(self):
        """The fastest joint."""
        task = self.task
        return max((abs(task.table[task.row[i]][1]) for i in task.plan.joints), default=0.0)
