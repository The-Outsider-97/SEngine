"""Scenario and simulation run contracts."""

from typing import Literal

from pydantic import Field

from .asset import Record


class RunSettings(Record):
    """Seconds, metres per second squared and ticks per second."""

    scenario: Literal["rigid-body", "rig-motion", "articulated"] = "rigid-body"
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

    @property
    def dt(self):
        return 1 / self.rate

    @property
    def ticks(self):
        return max(1, round(self.duration * self.rate))
