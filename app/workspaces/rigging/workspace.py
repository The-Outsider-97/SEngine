"""Joints, limits and animation clips."""

from dataclasses import dataclass

from ..workspace import BOTTOM, LEFT, RIGHT, Workspace


@dataclass(frozen=True)
class Rigging(Workspace):
    def status(self, session):
        rig = session.info.rig
        yield "SGEO rig" if rig and rig.joints else "No joints yet"
        yield f"Units: {session.info.unit}"
        yield f"SLAI worker: {session.worker_state()[1]}"
        yield f"Playing {session.clip.name}" if session.playing == "clip" else (
            "Unsaved changes" if session.dirty else "Saved"
        )


WORKSPACE = Rigging(
    "rigging", "Rigging",
    panels={
        "outliner": (LEFT, "Rig Hierarchy"), "properties": (RIGHT, "Properties"),
        "timeline": (BOTTOM, "Timeline"), "assets": (BOTTOM, "Assets"), "console": (BOTTOM, "Console"),
    },
    sizes=(294, 424, 212),
    side_columns=frozenset({RIGHT}),
    commands=("open", "save", None, "undo", "redo", None, "select", "move", "rotate", "reach", None,
              "local", "world", None, "frame"),
    header="title",
)
