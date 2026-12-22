"""Scene layout and import."""

from dataclasses import dataclass

from ..workspace import BOTTOM, LEFT, RIGHT, Workspace


@dataclass(frozen=True)
class Scene(Workspace):
    def status(self, session):
        yield "SGEO source"
        yield f"Units: {session.info.unit}"
        yield f"SLAI worker: {session.worker_state()[1]}"
        yield "Playing preview" if session.playing == "run" else (
            "Unsaved changes" if session.dirty else "Saved"
        )


WORKSPACE = Scene(
    "scene", "Scene",
    panels={
        "outliner": (LEFT, "Scene Outliner"), "properties": (RIGHT, "Properties"),
        "assets": (BOTTOM, "Asset Browser"), "console": (BOTTOM, "Console"),
        "diagnostics": (BOTTOM, "Diagnostics"),
    },
    commands=("import", "save", None, "undo", "redo", None, "select", "move", "rotate", "scale", None,
              "local", "world", None, "play", "step", "stop"),
    framed=True,
)
