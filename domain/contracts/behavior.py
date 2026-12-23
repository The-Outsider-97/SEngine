"""Playable input: which key asks for which action of a registered task."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, model_validator

from .asset import Record
from .environment import Parameters, TaskId
from .experiment import PolicyVersion
from .training import Score

Key = Annotated[str, Field(pattern=r"^([A-Z0-9]|Left|Right|Up|Down)$")]
Driver = Literal["player", "policy", "reference"]


class Binding(Record):
    key: Key
    action: str = Field(min_length=1, max_length=40)


class Bindings(Record):
    task: TaskId
    keys: tuple[Binding, ...] = Field(min_length=1, max_length=32)

    @model_validator(mode="after")
    def unique(self):
        if len({b.key for b in self.keys}) != len(self.keys):
            raise ValueError("a key can have one action")
        return self


class Played(Record):
    """One finished round. Seed and actions reproduce it exactly."""

    driver: Driver
    parameters: Parameters
    actions: tuple[Annotated[int, Field(ge=0, le=31)], ...] = Field(min_length=1, max_length=200)
    advised: int = Field(ge=0)  # how many actions were accepted proposals
    score: Score
    ended: str = Field(max_length=40)
    policy: PolicyVersion | None = None  # the exact parameters that acted


class Game(Record):
    """Playable settings and results of a project."""

    format: Literal[1] = 1
    project: UUID
    bindings: tuple[Bindings, ...] = Field(default=(), max_length=72)
    rounds: tuple[Played, ...] = Field(default=(), max_length=200)
