"""Experiment specifications and measured results."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, model_validator

from .asset import Hash, Record
from .authored import Compiled
from .environment import Conditions, Name, Parameters, Seed
from .training import Build, Score, Version

TUNABLE = {"arm-reach": ("tolerance", "payload", "gravity", "torque", "noise"),
           "drop-target": ("tolerance", "force", "gravity"),
           "authored": ("tolerance", "gravity", "mass", "friction", "strength", "noise", "spread")}


class Axis(Record):
    name: Name
    values: tuple[float, ...] = Field(min_length=1, max_length=24)


class PolicyVersion(Record):
    model: UUID
    version: Version
    parameter_hash: Hash


class ExperimentSpec(Record):
    """One question about a registered task, asked over a fixed set of episodes."""

    kind: Literal["compare", "sweep", "sensitivity", "random"]
    parameters: Parameters
    controllers: tuple[Literal["policy", "reference", "random"], ...] = Field(min_length=1, max_length=3)
    policy: PolicyVersion | None = None
    axis: Axis | None = None
    change: float = Field(default=0.1, gt=0, le=0.5)  # relative step of a sensitivity test
    seed: Seed = 1
    episodes: int = Field(default=20, ge=2, le=200)

    @model_validator(mode="after")
    def design(self):
        if ("policy" in self.controllers) != (self.policy is not None):
            raise ValueError("policy version")
        if len(set(self.controllers)) != len(self.controllers):
            raise ValueError("controllers repeat")
        if (self.kind == "sweep") != (self.axis is not None):
            raise ValueError("axis")
        if self.axis:
            if self.axis.name not in TUNABLE[self.parameters.task] or len(set(self.axis.values)) != len(self.axis.values):
                raise ValueError("axis")
            for value in self.axis.values:
                self.vary(self.axis.name, value)
        if self.kind == "random" and "policy" in self.controllers:
            raise ValueError("random starts are drawn by the Simulation Agent")
        points = len(self.axis.values) if self.axis else 1 + len(TUNABLE[self.parameters.task])
        if points * self.episodes * len(self.controllers) > 5000:
            raise ValueError("experiment quota")
        return self

    def vary(self, name, value):
        """The same task with one changed parameter, validated like any other."""
        return type(self.parameters).model_validate({**self.parameters.model_dump(), name: float(value)})


class Group(Record):
    """All episodes of one controller under one set of parameters."""

    label: str = Field(max_length=80)
    controller: Literal["policy", "reference", "random"]
    provider: Literal["SimulationAgent", "LearningAgent"]
    parameters: Parameters
    scenario: Hash
    scores: tuple[Score, ...] = Field(min_length=1, max_length=200)
    success: Annotated[float, Field(ge=0, le=1)]
    interval: tuple[float, float]  # 95 % interval of the mean reward
    reward: float
    distance: float
    success_interval: tuple[float, float] | None = None  # 95 % Wilson interval of the success rate
    tracks: tuple[Annotated[str, Field(pattern=r"^[0-9a-v]{1,200}$")], ...] = ()  # actions of every episode
    verified: int | None = Field(default=None, ge=0)  # episodes that a second simulation repeated exactly

    conditions: Conditions | None = None  # None: a record from before this was written down

    @model_validator(mode="after")
    def coverage(self):
        if self.tracks and len(self.tracks) != len(self.scores) or (self.verified or 0) > len(self.scores):
            raise ValueError("episodes and actions differ")
        return self


class Effect(Record):
    """Change of the mean reward per unit of one parameter."""

    controller: str
    parameter: Name
    delta: float
    effect: float


class Experiment(Record):
    format: Literal[1] = 1
    id: UUID
    name: str = Field(min_length=1, max_length=80)
    project: UUID
    project_revision: int = Field(ge=1)
    slai: str = Field(pattern=r"^[0-9a-f]{40}$")
    engine: str = Field(max_length=40)
    created: str = Field(max_length=40)
    spec: ExperimentSpec
    groups: tuple[Group, ...] = Field(min_length=1, max_length=100)
    effects: tuple[Effect, ...] = Field(default=(), max_length=40)
    replay: tuple[int, ...] = Field(default=(), max_length=200)  # actions of the first episode
    verified: bool  # every repeated episode was identical. `repeated` says how many that were
    seconds: float = Field(ge=0)
    schema_hash: Hash | None = None
    sengine: str | None = Field(default=None, max_length=40)
    build: Build | None = None

    @property
    def episodes(self):
        return sum(len(g.scores) for g in self.groups)

    @property
    def repeated(self):
        """Episodes that were simulated twice. Records from before version 0.1.0.dev2 repeated only the first."""
        return self.episodes if all(g.tracks for g in self.groups) else 1


class ExperimentPackage(Record):
    """An experiment that another project can repeat, with the frozen environment it ran in."""

    format: Literal[1] = 1
    experiment: Experiment
    environment: Compiled | None = None

    @model_validator(mode="after")
    def whole(self):
        used = {g.parameters.environment for g in self.experiment.groups if g.parameters.task == "authored"}
        if used != ({self.environment.key} if self.environment else set()):
            raise ValueError("environment of the experiment")
        return self
