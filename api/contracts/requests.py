"""Strict, closed local API. The generated JSON Schema is the wire contract."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, model_validator

from ...domain.contracts.asset import Hash
from ...domain.contracts.environment import Observed, Parameters, Result, Seed
from ...domain.contracts.project import Handle
from ...domain.contracts.training import TrainingSpec, Version
from ...settings import Contract

Coordinate = Annotated[float, Field(ge=-1e9, le=1e9)]
PIECE = 24_000  # characters of an environment in one frame, which quoting can double
Point = tuple[Coordinate, Coordinate, Coordinate]


class Scope(Contract):
    project: UUID
    revision: int = Field(ge=1)
    run: UUID
    workspace: Literal["diagnostic", "lab"]


class Header(Contract):
    protocol: Literal[1]
    session: UUID
    seq: int = Field(ge=1, le=2**53 - 1)
    request: UUID
    scope: Scope
    deadline_ns: int = Field(gt=0)


class Hello(Contract):
    op: Literal["hello"]
    schema_hash: str = Field(pattern="^[0-9a-f]{64}$")
    commit: str = Field(pattern="^[0-9a-f]{40}$")
    version: str
    sgeo: str


class Distance(Contract):
    op: Literal["spatial.distance"]
    source: Point
    target: Point
    artifact: Handle | None = None


class Rollout(Contract):
    op: Literal["simulation.rollout"]
    world: int = Field(gt=0)
    run: int = Field(gt=0)
    revision: int = Field(gt=0)
    actions: tuple[Annotated[int, Field(ge=0, le=2)], ...] = Field(
        min_length=1, max_length=64
    )


class Batch(Contract):
    """Edit commands follow the documents in the transfer, outside the frame quota."""

    size: int = Field(gt=0, le=8 * 1024**2)
    sha256: Hash


class Document(Contract):
    op: Literal[
        "sgeo.inspect", "sgeo.compile", "sgeo.edit", "sgeo.evaluate", "sgeo.copy"
    ]
    artifact: Handle
    other: Handle | None = None
    batch: Batch | None = None
    time: float | None = Field(default=None, ge=0, le=1e6)
    name: str | None = Field(default=None, min_length=1, max_length=255)
    segments: int = Field(default=32, ge=8, le=128)


class Control(Contract):
    op: Literal["stop", "health", "learning.train", "document.write"]


class Open(Contract):
    """Prove one capability now. The reply is the new state of all of them."""

    op: Literal["capability.open"]
    capability: Literal["simulation.study", "learning.evaluate"]


class EnvironmentPart(Contract):
    """One piece of a frozen environment. It can be used once the pieces hash to `key`."""

    op: Literal["environment.load"]
    key: Hash
    index: int = Field(ge=0, le=31)
    count: int = Field(ge=1, le=32)
    text: str = Field(min_length=1, max_length=PIECE)  # canonical JSON, which is ASCII

    @model_validator(mode="after")
    def place(self):
        if self.index >= self.count or not self.text.isascii():
            raise ValueError("environment piece")
        return self


Grant = Annotated[str, Field(min_length=16, max_length=8192, pattern=r"^[A-Za-z0-9_.=-]+$")]


class Weights(Contract):
    """A saved version of another policy of this project that a new policy starts from."""

    model: UUID
    version: Version
    policy: Hash


class LearningStart(Contract):
    """Authorise a job for this session. Repeating it for a live job renews the grant.

    `version` continues a saved version of `model`, `origin` copies one into the new `model`. The
    job only starts if the restored parameters hash to `policy`, or to `origin.policy`.
    """

    op: Literal["learning.start"]
    model: UUID
    job: UUID
    purpose: Literal["train", "evaluate"]
    spec: TrainingSpec
    digest: Hash
    schema_hash: Hash
    version: Version | None = None
    policy: Hash | None = None
    origin: Weights | None = None
    renew: bool = False  # only for a job that the worker still holds

    @model_validator(mode="after")
    def source(self):
        if (self.version is None) != (self.policy is None) or self.origin and (
                self.version or self.purpose != "train" or self.origin.model == self.model):
            raise ValueError("weights source")
        return self


class Lane(Contract):
    """The measured result of the previous decision and, unless the episode ended, the next state."""

    lane: int = Field(ge=0, le=63)
    episode: UUID
    mode: Literal["train", "evaluate"]
    sequence: int = Field(ge=0, le=1000)
    result: Result | None = None
    observed: Observed


class LearningStep(Contract):
    """One synchronous batch. `turn` counts batches of the job without gaps."""

    op: Literal["learning.step"]
    job: UUID
    grant: Grant
    turn: int = Field(ge=1, le=2**53 - 1)
    lanes: tuple[Lane, ...] = Field(min_length=1, max_length=64)


class LearningSave(Contract):
    op: Literal["learning.checkpoint"]
    job: UUID
    grant: Grant
    policy: Hash


class LearningRestore(Contract):
    op: Literal["learning.restore"]
    job: UUID
    grant: Grant
    version: Version
    policy: Hash


class LearningStatus(Contract):
    op: Literal["learning.status", "learning.stop", "learning.abort"]
    job: UUID
    grant: Grant


class LearningStore(Contract):
    """Saved versions of one policy: which of the named ones exist, or delete them."""

    op: Literal["learning.versions", "learning.prune"]
    model: UUID
    versions: tuple[Version, ...] = Field(min_length=1, max_length=32)


class LearningExport(Contract):
    op: Literal["learning.export"]
    model: UUID
    version: Version
    policy: Hash


class LearningImport(Contract):
    """Weights from a policy package. They enter as a new policy and are checked before use."""

    op: Literal["learning.import"]
    model: UUID
    version: Version
    policy: Hash
    schema_hash: Hash
    sha256: Hash
    archive: str = Field(min_length=4, max_length=56000, pattern=r"^[A-Za-z0-9+/]+={0,2}$")


Code = Annotated[int, Field(ge=-2, le=31)]  # -1 reference controller, -2 random legal action


class Case(Contract):
    """One simulated episode. A missing action list means its last entry repeats."""

    name: str = Field(min_length=1, max_length=60)
    parameters: Parameters
    seed: Seed
    actions: tuple[Code, ...] = Field(min_length=1, max_length=200)


class Study(Contract):
    op: Literal["simulation.study"]
    schema_hash: Hash
    cases: tuple[Case, ...] = Field(min_length=1, max_length=48)


class Sampling(Contract):
    """Monte Carlo episodes with starts drawn by the Simulation Agent."""

    op: Literal["simulation.sample"]
    schema_hash: Hash
    case: Case
    samples: int = Field(ge=1, le=48)


Finite = Annotated[float, Field(ge=-1e12, le=1e12)]


class Analysis(Contract):
    """Statistics over measured values. Effects need one changed value per parameter."""

    op: Literal["simulation.analyse"]
    kind: Literal["distribution", "effects"]
    values: tuple[Finite, ...] = Field(min_length=1, max_length=2000)
    names: tuple[Annotated[str, Field(pattern=r"^[a-z][a-z0-9_.]{0,39}$")], ...] = Field(default=(), max_length=16)
    deltas: tuple[Finite, ...] = Field(default=(), max_length=16)

    @model_validator(mode="after")
    def design(self):
        n = len(self.names)
        if self.kind == "effects" and (
            not n or len(set(self.names)) != n or len(self.deltas) != n
            or len(self.values) != n + 1 or not all(self.deltas)
        ) or self.kind == "distribution" and (n or self.deltas):
            raise ValueError("analysis design")
        return self




class Request(Header):
    kind: Literal["request"]
    body: Annotated[
        Hello | Distance | Rollout | Document | Control | Open | EnvironmentPart | LearningStart | LearningStep | LearningSave
        | LearningRestore | LearningStatus | LearningStore | LearningExport | LearningImport | Study | Sampling | Analysis,
        Field(discriminator="op"),
    ]
