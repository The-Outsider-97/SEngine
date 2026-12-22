"""Experiment stays closed until the engine has the services it needs."""

from ..workspace import Workspace

WORKSPACE = Workspace(
    "experiment", "Experiment",
    unavailable="Experiment needs engine services that this build does not include.",
)
