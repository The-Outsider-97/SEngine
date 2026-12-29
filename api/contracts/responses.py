import json
from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, TypeAdapter

from ...domain.contracts.asset import Changes, DocumentInfo, Hash
from ...domain.contracts.environment import Instant
from ...domain.contracts.training import Checkpoint, PolicyRef, Score, Update
from ...settings import Contract
from ...utils.engine_helpers import digest
from ..events.event_types import Event
from .requests import Header, Hello, Request


class Capability(Contract):
    """`deferred` starts and proves itself with the first use."""

    status: Literal["ready", "deferred", "unavailable", "incompatible"]
    reason: str = Field(min_length=1, max_length=128)


class Health(Contract):
    op: Literal["hello", "health", "capability.open"]
    identity: Hello
    python: str
    executable: str
    pid: int
    registered: tuple[str, ...]
    capabilities: dict[str, Capability]
    policy: str | None


class Measurement(Contract):
    op: Literal["spatial.distance"]
    distance: float = Field(ge=0)
    metric: Literal["euclidean"]
    agent: Literal["SpatialAgent"]


class Prediction(Contract):
    op: Literal["simulation.rollout"]
    tick: int = Field(gt=0, le=64)
    x: float
    z: float
    vx: float
    vz: float


class DocumentResult(Contract):
    """Sizes of the consecutive transfer spans: source, description, payload."""

    op: Literal[
        "sgeo.inspect", "sgeo.compile", "sgeo.edit", "sgeo.evaluate", "sgeo.copy"
    ]
    source_hash: Hash
    info_size: int = Field(gt=0, le=4 * 1024**2)
    info_hash: Hash
    source_size: int = Field(gt=0, le=16 * 1024**2)
    compiled_size: int = Field(ge=0, le=64 * 1024**2)
    compiled_hash: Hash
    hit: bool
    validation_ns: int
    compilation_ns: int


class Stopped(Contract):
    op: Literal["stop"]


class Authorised(Contract):
    """A signed, expiring and revocable grant for one job."""

    op: Literal["learning.start"]
    job: UUID
    grant: str
    expires: float
    agent: Literal["LearningAgent"]
    algorithm: str
    policy: PolicyRef
    checkpoints: tuple[Checkpoint, ...] = Field(max_length=64)
    renewed: bool


class Choice(Contract):
    """A proposed action. The host checks it again before it executes it."""

    lane: int
    episode: UUID
    sequence: int
    at: Instant
    action: int = Field(ge=0, le=31)
    probability: float = Field(ge=0, le=1)


class Decisions(Contract):
    op: Literal["learning.step"]
    job: UUID
    turn: int
    policy: PolicyRef
    choices: tuple[Choice, ...]
    updates: tuple[Update, ...]


class Saved(Contract):
    op: Literal["learning.checkpoint", "learning.restore"]
    job: UUID
    created: bool
    checkpoint: Checkpoint


class LearnerState(Contract):
    op: Literal["learning.status", "learning.stop", "learning.abort"]
    job: UUID
    policy: PolicyRef
    live: int = Field(ge=0)
    turn: int = Field(ge=0)
    applied: int = Field(ge=0)
    rejected: dict[str, int]
    checkpoints: tuple[Checkpoint, ...] = Field(max_length=64)


class EnvironmentState(Contract):
    op: Literal["environment.load"]
    key: Hash
    ready: bool  # all pieces arrived and the environment can be used


class Stored(Contract):
    """The named versions that exist, and what the whole policy occupies."""

    op: Literal["learning.versions", "learning.prune", "learning.import"]
    model: UUID
    checkpoints: tuple[Checkpoint, ...] = Field(max_length=32)
    items: int = Field(ge=0)
    bytes: int = Field(ge=0)


class Package(Contract):
    """One checkpoint of SLAI's checkpoint store as a base64 archive. It holds no key and no path."""

    op: Literal["learning.export"]
    model: UUID
    checkpoint: Checkpoint
    sha256: Hash
    archive: str = Field(max_length=56000)


class CaseResult(Contract):
    name: str
    track: str = Field(max_length=200)  # executed actions, one base-32 digit each
    score: Score


class StudyResult(Contract):
    op: Literal["simulation.study", "simulation.sample"]
    agent: Literal["SimulationAgent"]
    results: tuple[CaseResult, ...]


class Summary(Contract):
    count: int
    mean: float
    deviation: float
    low: float
    high: float
    minimum: float
    maximum: float
    converged: bool


class AnalysisResult(Contract):
    op: Literal["simulation.analyse"]
    agent: Literal["SimulationAgent"]
    summary: Summary | None = None
    effects: dict[str, float] = Field(default_factory=dict)


class Failure(Contract):
    op: Literal["error"]
    attempted: str
    code: Literal[
        "permission",
        "version",
        "dependency",
        "timeout",
        "capability",
        "authority",
        "transport",
        "internal",
        "asset",
        "conflict",
    ]
    reason: Literal["authored_source"] | None = None


class Response(Header):
    kind: Literal["response"]
    body: Annotated[
        Health | Measurement | Prediction | DocumentResult | Authorised | Decisions | Saved | LearnerState
        | Stored | Package | EnvironmentState
        | StudyResult | AnalysisResult | Stopped | Failure,
        Field(discriminator="op"),
    ]


WIRE = TypeAdapter(Annotated[Request | Event | Response, Field(discriminator="kind")])


def schema_bytes():
    """Frames, plus the edit batch and description that travel in the transfer file."""
    schema = WIRE.json_schema()
    schema["x-transfer"] = {
        "batch": Changes.json_schema(),
        "description": DocumentInfo.model_json_schema(),
    }
    return json.dumps(schema, sort_keys=True, separators=(",", ":")).encode()


def fingerprint():
    return digest(schema_bytes())
