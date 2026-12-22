"""Joints and named clips read from, and written to, authoritative SGEO animation."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, model_validator

from .asset import Record, Vec

Seconds = Annotated[float, Field(ge=0, le=1e6)]
Channel = Annotated[tuple[Annotated[float, Field(ge=-1e9, le=1e9)], ...], Field(min_length=1, max_length=4)]
Property = Literal["translation", "rotation_angle", "rotation_quaternion", "scale", "visibility", "joint"]
WIDTH = {"translation": 3, "rotation_quaternion": 4, "scale": 3}


class Keyframe(Record):
    time: Seconds
    value: Channel
    incoming: Channel | None = None
    outgoing: Channel | None = None


class Track(Record):
    """One animated property. A window plays the keys at another time or speed."""

    object: UUID
    property: Property
    interpolation: Literal["step", "linear", "cubic", "slerp"] = "linear"
    axis: Vec | None = None
    keys: tuple[Keyframe, ...] = Field(min_length=1, max_length=10000)
    start: Seconds = 0.0
    speed: float = Field(default=1.0, gt=0, le=1e4)
    span: float | None = Field(default=None, gt=0, le=1e6)
    repeat: int = Field(default=1, ge=1, le=1024)
    playback: Literal["once", "reverse", "loop", "pingpong"] = "once"

    @model_validator(mode="after")
    def shape(self):
        width = WIDTH.get(self.property, 1)
        cubic = self.interpolation == "cubic"
        previous = -1.0
        for key in self.keys:
            if key.time <= previous:
                raise ValueError("keys must increase in time")
            previous = key.time
            if len(key.value) != width or any(
                (t is not None) != cubic or t is not None and len(t) != width
                for t in (key.incoming, key.outgoing)
            ):
                raise ValueError("key shape")
        if (self.property == "rotation_angle") != (self.axis is not None):
            raise ValueError("track axis")
        return self


class Joint(Record):
    object: UUID
    kind: Literal["fixed", "revolute", "prismatic"]
    axis: Vec = (0.0, 0.0, 1.0)
    lower: float = Field(default=0.0, ge=-1e9, le=1e9)
    upper: float = Field(default=0.0, ge=-1e9, le=1e9)
    value: float = Field(default=0.0, ge=-1e9, le=1e9)

    @model_validator(mode="after")
    def limits(self):
        if self.kind != "fixed" and (
            not self.lower <= self.value <= self.upper or not any(self.axis)
        ):
            raise ValueError("joint limits")
        return self


class Clip(Record):
    id: UUID
    name: str = Field(min_length=1, max_length=128)
    duration: float = Field(gt=0, le=1e6)
    tracks: tuple[Track, ...] = Field(max_length=512)

    @model_validator(mode="after")
    def window(self):
        for t in self.tracks:
            if t.span is None and t.keys[-1].time > self.duration:
                raise ValueError("key outside clip")
            if t.span is not None and (
                t.keys[-1].time > t.span
                or t.start + t.repeat * t.span / t.speed > self.duration + 1e-9
            ):
                raise ValueError("window outside clip")
        return self


class Rig(Record):
    """Angles are radians. Lengths use the document unit."""

    joints: tuple[Joint, ...] = Field(default=(), max_length=256)
    clips: tuple[Clip, ...] = Field(default=(), max_length=64)
    active: UUID | None = None

    @model_validator(mode="after")
    def identity(self):
        clips = {c.id for c in self.clips}
        if len(clips) != len(self.clips) or self.active is not None and self.active not in clips:
            raise ValueError("clip identity")
        if len({j.object for j in self.joints}) != len(self.joints):
            raise ValueError("duplicate joint")
        return self
