"""Training stays closed until the engine has the services it needs."""

from ..workspace import Workspace

WORKSPACE = Workspace(
    "training", "Training",
    unavailable="Training needs engine services that this build does not include.",
)
