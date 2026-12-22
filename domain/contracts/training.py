"""Training jobs, policy versions and evaluation evidence."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, model_validator

from .asset import Hash, Record
from .environment import DropParameters, Parameters, Seed

Version = Annotated[str, Field(pattern=r"^s\d{8}-[0-9a-f]{12}$")]
Split = Literal["fixed", "held-out"]
# Seed ranges never overlap, so an evaluated episode was never trained on.
TRAIN_SEEDS = range(0, 1_000_000_000)
FIXED_SEEDS = range(1_000_000_000, 1_100_000_000)
HELD_OUT_SEEDS = range(1_100_000_000, 1_200_000_000)


class Learner(Record):
    """Hyperparameters of SLAI's residual softmax policy gradient learner."""

    seed: int = Field(default=1, ge=0, le=2**31 - 1)
    learning_rate: float = Field(default=8.0, gt=0, le=100)
    gamma: float = Field(default=0.9, ge=0, le=1)
    entropy: float = Field(default=0.002, ge=0, le=1)
    baseline_momentum: float = Field(default=0.9, ge=0, lt=1)
    max_grad_norm: float = Field(default=5.0, gt=0, le=1000)


class Budget(Record):
    """Hard limits of one job. Episodes are simulated in batches of `lanes`."""

    lanes: int = Field(default=16, ge=1, le=48)
    updates: int = Field(default=100, ge=1, le=5000)
    minutes: float = Field(default=30.0, gt=0, le=720)
    evaluate_every: int = Field(default=10, ge=0, le=5000)
    evaluation_episodes: int = Field(default=48, ge=1, le=500)

    @model_validator(mode="after")
    def versions(self):
        """Every evaluation saves a version."""
        if self.evaluate_every and self.updates / self.evaluate_every > 60:
            raise ValueError("too many evaluations")
        return self


class TrainingSpec(Record):
    """Everything that defines a job. Its digest binds the authorisation."""

    parameters: Parameters
    learner: Learner = Learner()
    budget: Budget = Budget()

    @classmethod
    def preset(cls, parameters):
        """Settings that were measured to learn each task from zero."""
        learner = Learner(learning_rate=1.0, gamma=0.95, entropy=0.001) if isinstance(
            parameters, DropParameters) else Learner()
        updates = 60 if isinstance(parameters, DropParameters) else 100
        return cls(parameters=parameters, learner=learner, budget=Budget(updates=updates))

    def seeds(self, first, count):
        """Training episodes number `first` onwards."""
        if first + count >= 2**20:
            raise ValueError("episode quota")
        base = (self.learner.seed % 900) * 2**20
        return range(base + first, base + first + count)

    def evaluation(self, split):
        base = {"fixed": FIXED_SEEDS, "held-out": HELD_OUT_SEEDS}[split]
        return base[: self.budget.evaluation_episodes]


class PolicyRef(Record):
    """Exact parameters that answered or were saved."""

    parameter_hash: Hash
    state_hash: Hash
    step: int = Field(ge=0)
    episodes: int = Field(ge=0)
    transitions: int = Field(ge=0)


class Update(Record):
    """One applied or skipped gradient step, as SLAI reported it."""

    applied: bool
    reason: str | None = Field(default=None, max_length=120)
    before: Hash
    after: Hash
    step: int = Field(ge=0)
    episodes: int = Field(ge=0)
    transitions: int = Field(ge=0)
    credited: int = Field(ge=0)
    loss: float | None = None
    entropy: float | None = None
    gradient: float | None = None
    baseline: float | None = None


class Checkpoint(Record):
    version: Version
    checkpoint: str = Field(min_length=1, max_length=120)
    parent: str | None = Field(default=None, max_length=120)
    policy: PolicyRef
    schema_hash: Hash
    created: str = Field(max_length=64)


class Score(Record):
    """Measured outcome of one finished episode."""

    seed: Seed
    outcome: str = Field(max_length=40)
    success: bool
    reward: float
    decisions: int = Field(ge=0)
    distance: float
    digest: Hash


class Evaluation(Record):
    """Greedy episodes without learning. `controller` names what chose the actions."""

    controller: Literal["policy", "random", "reference"]
    split: Split
    scenario: Hash
    policy: PolicyRef | None = None
    scores: tuple[Score, ...] = Field(min_length=1, max_length=2000)

    @model_validator(mode="after")
    def identity(self):
        if (self.controller == "policy") != (self.policy is not None):
            raise ValueError("policy identity")
        return self

    @property
    def success(self):
        return sum(s.success for s in self.scores) / len(self.scores)

    @property
    def reward(self):
        return sum(s.reward for s in self.scores) / len(self.scores)

    @property
    def distance(self):
        return sum(s.distance for s in self.scores) / len(self.scores)


class VersionRecord(Record):
    """Project-owned evidence for one saved policy version. Weights stay with the SLAI worker."""

    format: Literal[1] = 1
    model: UUID
    job: UUID
    name: str = Field(min_length=1, max_length=80)
    project: UUID
    project_revision: int = Field(ge=1)
    slai: str = Field(pattern=r"^[0-9a-f]{40}$")
    sengine: str = Field(max_length=40)
    engine: str = Field(max_length=40)
    python: str = Field(max_length=20)
    spec: TrainingSpec
    scenario: Hash
    checkpoint: Checkpoint
    restored_from: Version | None = None
    evaluations: tuple[Evaluation, ...] = Field(max_length=8)
    seconds: float = Field(ge=0)
    stopped: Literal["budget", "time", "user", "running", "failed"]
