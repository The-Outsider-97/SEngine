"""Training jobs, policy versions and evaluation evidence."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, model_validator

from .asset import Hash, Record
from .authored import Compiled
from .environment import Conditions, DropParameters, Parameters, Seed

Version = Annotated[str, Field(pattern=r"^s\d{8}-[0-9a-f]{12}$")]
Split = Literal["fixed", "held-out"]
# Seed ranges never overlap, so an evaluated episode was never trained on.
TRAIN_SEEDS = range(0, 1_000_000_000)
FIXED_SEEDS = range(1_000_000_000, 1_100_000_000)
HELD_OUT_SEEDS = range(1_100_000_000, 1_200_000_000)
# The end of the held-out range, which no final evaluation and no numbered experiment uses.
DRAWN_SEEDS = HELD_OUT_SEEDS[90_000_000:]
BLOCKS, BLOCK = 900, 2**20  # training episodes: one block for each learner seed below BLOCKS, then again from the first
MANUAL_SAVES = 20  # evaluated versions that an operator may ask for during one job


class Learner(Record):
    """Hyperparameters of SLAI's residual softmax policy gradient learner."""

    seed: int = Field(default=1, ge=0, le=2**31 - 1)
    learning_rate: float = Field(default=8.0, gt=0, le=100)
    gamma: float = Field(default=0.9, ge=0, le=1)
    entropy: float = Field(default=0.002, ge=0, le=1)
    baseline_momentum: float = Field(default=0.9, ge=0, lt=1)
    max_grad_norm: float = Field(default=5.0, gt=0, le=1000)


class Budget(Record):
    """Hard limits of one job. Episodes are simulated in batches of `lanes`.

    `minutes` counts active time: baselines, training and evaluations, but no pause. The last
    evaluation of the chosen version has its own allowance, `final_minutes`. The host and the
    worker both enforce these limits and the quotas below.
    """

    lanes: int = Field(default=16, ge=1, le=48)
    updates: int = Field(default=100, ge=1, le=5000)
    minutes: float = Field(default=30.0, gt=0, le=720)
    final_minutes: float = Field(default=5.0, gt=0, le=60)
    evaluate_every: int = Field(default=10, ge=0, le=5000)
    evaluation_episodes: int = Field(default=48, ge=1, le=500)

    @model_validator(mode="after")
    def versions(self):
        """Every evaluation saves a version."""
        if self.evaluate_every and self.updates / self.evaluate_every > 60:
            raise ValueError("too many evaluations")
        return self

    @property
    def training_episodes(self):
        return self.updates * self.lanes

    @property
    def evaluations(self):
        """Policy evaluations: at the start, on schedule, one cut short, at the end, on held-out seeds and by hand."""
        return (self.updates // self.evaluate_every if self.evaluate_every else 0) + 4 + MANUAL_SAVES

    @property
    def seconds(self):
        """Active time of the whole job, both allowances together."""
        return (self.minutes + self.final_minutes) * 60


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
        if first + count >= BLOCK:
            raise ValueError("episode quota")
        base = (self.learner.seed % BLOCKS) * BLOCK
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
    digest: Hash  # final state
    trajectory: Hash | None = None  # every state, observation, action, reward and the ending, in order


class Evaluation(Record):
    """Greedy episodes without learning. `controller` names what chose the actions."""

    controller: Literal["policy", "random", "reference"]
    split: Split
    scenario: Hash
    policy: PolicyRef | None = None
    scores: tuple[Score, ...] = Field(min_length=1, max_length=2000)
    verified: int | None = Field(default=None, ge=0)  # episodes that a second simulation repeated exactly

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


class SeedRange(Record):
    """Environment seeds that were used, `count` of them from `first` onwards."""

    first: Seed
    count: int = Field(ge=1, le=BLOCK)

    @property
    def stop(self):
        return self.first + self.count


Trained = Annotated[tuple[SeedRange, ...], Field(max_length=2000)]


class Origin(Record):
    """The version whose weights another policy started from."""

    project: UUID
    model: UUID
    version: Version
    scenario: Hash


class Build(Record):
    """The program that produced a result. Exact replay is only promised within one build."""

    platform: str = Field(max_length=80)
    native: Hash  # the compiled native module
    numpy: str = Field(max_length=40)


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
    origin: Origin | None = None
    build: Build | None = None
    # Every environment seed these weights learned from, with those of the versions they grew from.
    # None: a record from before this was written down, or weights that grew from such a record.
    trained: Trained | None = None
    conditions: Conditions | None = None  # None: a record from before this was written down
    evaluations: tuple[Evaluation, ...] = Field(max_length=8)
    seconds: float = Field(ge=0)
    stopped: Literal["budget", "time", "user", "running", "failed"]


class PolicyPackage(Record):
    """One version for another project or computer: weights and evidence, no key and no path.

    The digests prove that the file is complete, not who made it. An import therefore measures the
    policy again and only keeps what it measured itself.
    """

    format: Literal[1] = 1
    record: VersionRecord
    sha256: Hash
    environment: Compiled | None = None  # what a user-defined task needs to run elsewhere
    archive: str = Field(min_length=4, max_length=56000, pattern=r"^[A-Za-z0-9+/]+={0,2}$")
