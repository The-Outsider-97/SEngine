"""What a decision-making task observes, may do and is paid for. SI units throughout."""

from typing import Annotated, Literal

from pydantic import Field

from ...utils.engine_helpers import canonical_bytes, digest
from .asset import Hash, Record

Name = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_.-]{0,39}$")]
Seed = Annotated[int, Field(ge=0, le=2**31 - 1)]
TaskId = Annotated[str, Field(pattern=r"^(arm-reach|drop-target|authored-[0-9a-f]{16})$")]


class Term(Record):
    """One observed number. The feature is value / scale, clipped to [-limit, limit]."""

    name: Name
    unit: Literal["rad", "rad/s", "m", "m/s", "1"]
    scale: float = Field(gt=0, le=1e6)
    limit: float = Field(default=3.0, gt=0, le=100)


class Action(Record):
    name: Name
    label: str = Field(min_length=1, max_length=60)


class Environment(Record):
    """Identity of a native model. Everything here changes the fingerprint, except `limits`."""

    id: TaskId
    version: int = Field(ge=1)
    engine: str
    gravity_axis: Literal["-z"] = "-z"
    timestep: float = Field(gt=0, le=0.05)
    substeps: int = Field(ge=1, le=16)
    decision_ticks: int = Field(ge=1, le=60)
    observation: tuple[Term, ...] = Field(min_length=1, max_length=64)
    actions: tuple[Action, ...] = Field(min_length=2, max_length=32)
    reward: tuple[Name, ...]
    outcomes: tuple[Name, ...]
    limits: str = Field(max_length=600)
    origin: Hash | None = None  # the compiled environment behind a user-defined task

    def plain(self, **options):
        """Without `origin` for a built-in task, whose fingerprints are older than that field."""
        out = self.model_dump(mode="json", **options)
        if self.origin is None:
            del out["origin"]
        return out

    @property
    def schema(self):
        """Fingerprint a policy depends on: ordered features, scales, actions and timing."""
        return digest(canonical_bytes(self.plain(exclude={"limits"})))


class ReachParameters(Record):
    """Tunable physics and rules of the arm task."""

    task: Literal["arm-reach"] = "arm-reach"
    horizon: int = Field(default=80, ge=5, le=200)
    tolerance: float = Field(default=0.06, ge=0.01, le=0.2)
    payload: float = Field(default=0.0, ge=0, le=10)
    gravity: float = Field(default=9.81, ge=0, le=30)
    torque: float = Field(default=1.0, ge=0.05, le=2)
    noise: float = Field(default=0.0, ge=0, le=0.1)


class DropParameters(Record):
    """Tunable physics and rules of the drop task."""

    task: Literal["drop-target"] = "drop-target"
    horizon: int = Field(default=40, ge=5, le=64)
    tolerance: float = Field(default=0.08, ge=0.01, le=0.5)
    force: float = Field(default=5.0, ge=0.5, le=20)
    gravity: float = Field(default=9.81, ge=1, le=30)


class AuthoredParameters(Record):
    """Tunable physics and rules of a user-defined environment. The factors are relative to its scene."""

    task: Literal["authored"] = "authored"
    environment: Hash
    horizon: int = Field(default=80, ge=5, le=200)
    tolerance: float = Field(default=0.05, ge=0.001, le=10)
    gravity: float = Field(default=9.81, ge=0, le=30)
    mass: float = Field(default=1.0, ge=0.1, le=10)
    friction: float = Field(default=1.0, ge=0, le=5)
    strength: float = Field(default=1.0, ge=0.05, le=3)  # of motors and thrusters
    noise: float = Field(default=0.0, ge=0, le=0.2)  # of every sensor, as a part of its scale
    latency: int = Field(default=0, ge=0, le=3)  # decisions between an action and its effect
    spread: float = Field(default=1.0, ge=0, le=2)  # of the random start


Parameters = Annotated[ReachParameters | DropParameters | AuthoredParameters, Field(discriminator="task")]


def task_key(parameters):
    """The one name of the task that parameters belong to."""
    return f"authored-{parameters.environment[:16]}" if parameters.task == "authored" else parameters.task


def scenario_hash(environment, parameters):
    """Identity of one environment with one set of parameters."""
    return digest(canonical_bytes({"environment": environment.plain(),
                                   "parameters": parameters.model_dump(mode="json")}))


Words = Annotated[str, Field(min_length=1, max_length=160)]


class Limit(Record):
    """The largest effort of one actuator."""

    name: str = Field(min_length=1, max_length=80)
    unit: Literal["N", "N m"]
    most: float = Field(ge=0, le=1e6)


class Conditions(Record):
    """The physics behind a measured result, as far as it decides what the result is worth."""

    help: tuple[Words, ...] = Field(default=(), max_length=16)  # what acts on a model from outside, which a real one lacks
    wing: float | None = Field(default=None, gt=0, le=100)  # force on wings, relative to the given air. None: no wings
    actuators: tuple[Limit, ...] = Field(default=(), max_length=64)
    contact: Literal["pyramidal", "elliptic"]  # friction cone. The elliptic one also resists creeping
    solver: str = Field(min_length=1, max_length=80)
    timestep: float = Field(gt=0, le=0.05)
    substeps: int = Field(ge=1, le=64)
    noise: float = Field(default=0.0, ge=0, le=1)  # of the sensors, in the measure of the task
    latency: int = Field(default=0, ge=0, le=10)  # decisions

    @property
    def assisted(self):
        """Whether the result says something about a real model at all."""
        return bool(self.help) or self.wing not in (None, 1.0)

    def __str__(self):
        out = list(self.help)
        if self.wing not in (None, 1.0):
            out.append(f"wings get {self.wing:g} times the force of the given air")
        return "; ".join(out) or "none"


class Instant(Record):
    """Where in which native world a value was read."""

    world: int = Field(gt=0)
    run: int = Field(gt=0)
    revision: int = Field(gt=0)
    tick: int = Field(ge=0)


class Observed(Record):
    at: Instant
    features: tuple[float, ...] = Field(min_length=1, max_length=64)
    mask: tuple[bool, ...] = Field(min_length=2, max_length=32)


class Result(Record):
    """Measured consequence of one executed action."""

    action: int = Field(ge=0, le=31)
    reward: float = Field(ge=-10, le=10)
    terminated: bool
    truncated: bool
    outcome: Name | None = None


__all__ = ["Action", "AuthoredParameters", "Conditions", "DropParameters", "Environment", "Hash", "Instant", "Limit", "Observed", "Parameters",
           "ReachParameters", "Result", "Seed", "TaskId", "Term", "scenario_hash", "task_key"]
