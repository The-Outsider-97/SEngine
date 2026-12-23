"""Scenario and simulation run contracts."""

import re
from typing import Literal

from pydantic import Field, field_validator

from .asset import Record

# What a model can do in an automatic run, besides playing one of its clips.
HOLD, LOOSE, PUSH = "hold", "loose", "push"


class RunSettings(Record):
    """Seconds, metres per second squared and ticks per second."""

    # "auto" takes any scene: joints are physical, and `action` says what the model does.
    scenario: Literal["auto", "rigid-body", "rig-motion", "articulated"] = "rigid-body"
    action: str = Field(default="", max_length=36)  # a clip as 32 hex digits, "hold", "loose" or "push". Empty lets the scene decide
    # Help from outside for a creature that moves freely, in an automatic run. "auto" lets the action decide.
    support: Literal["auto", "none", "upright", "carry"] = "auto"
    density: float | None = Field(default=None, gt=0, le=30000)  # kg/m³ of moving solids without a mass. None lets the project decide
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    gravity: float = Field(default=-9.81, ge=-100, le=100)
    rate: Literal[30, 60, 120, 240] = 60
    duration: float = Field(default=4.0, ge=0.1, le=120)
    # Physical joints in an articulated run. With "springy" those that the clip leaves alone give way and swing back.
    motors: Literal["follow", "springy", "off"] = "follow"
    grip: bool = True  # contacts hold on slopes and under loads instead of creeping
    air: bool = False  # drag on what moves, and lift on thin parts
    wind: float = Field(default=0.0, ge=0, le=60)  # m/s, needs air
    wind_angle: float = Field(default=0.0, ge=-360, le=360)  # degrees from +X towards +Y, where the wind blows to
    reset: Literal["initial", "restart"] = "initial"

    @field_validator("action")
    @classmethod
    def known(cls, value):
        if value not in ("", HOLD, LOOSE, PUSH) and not re.fullmatch("[0-9a-f]{32}", value):
            raise ValueError("unknown action")
        return value

    @property
    def dt(self):
        return 1 / self.rate

    @property
    def ticks(self):
        return max(1, round(self.duration * self.rate))
