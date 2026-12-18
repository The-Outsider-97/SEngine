import json
from typing import Annotated, Literal

from pydantic import Field, TypeAdapter

from ...settings import Contract
from ...utils.engine_helpers import digest
from ..events.event_types import Event
from .requests import Header, Hello, Request


class Capability(Contract):
    status: Literal["ready", "unavailable", "incompatible"]
    reason: str = Field(min_length=1, max_length=128)


class Health(Contract):
    op: Literal["hello", "health"]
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


class Stopped(Contract):
    op: Literal["stop"]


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
    ]


class Response(Header):
    kind: Literal["response"]
    body: Annotated[
        Health | Measurement | Prediction | Stopped | Failure, Field(discriminator="op")
    ]


WIRE = TypeAdapter(Annotated[Request | Event | Response, Field(discriminator="kind")])


def schema_bytes():
    return json.dumps(
        WIRE.json_schema(), sort_keys=True, separators=(",", ":")
    ).encode()


def fingerprint():
    return digest(schema_bytes())
