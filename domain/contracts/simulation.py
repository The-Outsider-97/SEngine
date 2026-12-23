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
    motors: Literal["follow", "off"] = "follow"  # of physical joints in an articulated run
    reset: Literal["initial", "restart"] = "initial"

    @property
    def dt(self):
        return 1 / self.rate

    @property
    def ticks(self):
        return max(1, round(self.duration * self.rate))
