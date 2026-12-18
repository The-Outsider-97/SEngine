"""SGEO boundary for already validated source values."""

from dataclasses import dataclass
from math import isfinite


def metres(value: float, unit: str) -> float:
    if (
        type(value) not in (int, float)
        or not isfinite(value)
        or unit not in ("mm", "cm", "m")
    ):
        raise ValueError("unsupported source length")
    return value * {"mm": 0.001, "cm": 0.01, "m": 1.0}[unit]


@dataclass(frozen=True)
class Proposal:
    action: int
    predicted_x: float
    tick: int
    origin: str = "local target ranking of governed SimulationAgent rollouts"
