"""Turns an experiment specification into exact groups of episodes."""

from dataclasses import dataclass

from ..domain.contracts.experiment import TUNABLE
from ..domain.contracts.training import HELD_OUT_SEEDS

RESERVED = 1000  # held-out seeds that training jobs use for their own evaluation


@dataclass(frozen=True)
class Cell:
    label: str
    controller: str
    parameters: object
    parameter: str | None = None
    delta: float = 0.0


def seeds(spec):
    """Common episodes for every group, so differences come from the change alone."""
    first = RESERVED + (spec.seed % 400_000) * 200
    return HELD_OUT_SEEDS[first:first + spec.episodes]


def step(spec, name):
    """The changed value and its signed difference, kept inside the allowed range."""
    base = getattr(spec.parameters, name)
    field = type(spec.parameters).model_fields[name]
    high = next(m.le for m in field.metadata if hasattr(m, "le"))
    delta = abs(base) * spec.change or high * spec.change
    if base + delta > high:
        delta = -delta
    return base + delta, (base + delta) - base


def plan(spec):
    out = []
    for controller in spec.controllers:
        if spec.kind == "sweep":
            for value in spec.axis.values:
                out.append(Cell(f"{spec.axis.name} = {value:g}", controller, spec.vary(spec.axis.name, value)))
            continue
        out.append(Cell("Random starts" if spec.kind == "random" else "Baseline", controller, spec.parameters))
        if spec.kind == "sensitivity":
            for name in TUNABLE[spec.parameters.task]:
                value, delta = step(spec, name)
                out.append(Cell(f"{name} = {value:g}", controller, spec.vary(name, value), name, delta))
    return out
