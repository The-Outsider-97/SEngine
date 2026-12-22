"""Game stays closed until the engine has the services it needs."""

from ..workspace import Workspace

WORKSPACE = Workspace(
    "game", "Game",
    unavailable="Game needs engine services that this build does not include.",
)
