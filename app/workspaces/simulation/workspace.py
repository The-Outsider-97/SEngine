"""Physics preview of the open scene. Nothing here writes to the document."""

from dataclasses import dataclass

from ..workspace import BOTTOM, LEFT, RIGHT, Workspace


@dataclass(frozen=True)
class Simulation(Workspace):
    def status(self, session):
        run = session.run
        if session.trouble is not None:
            yield "Simulation cannot run"
        elif session.building is not None:
            yield "Preparing the physics"
        elif run is None:
            yield "Simulation ready"
        elif session.playing == "run":
            yield "Simulation running"
        else:
            yield "Simulation preview"
        # The run holds the revision it was compiled from.
        same = run is None or run.asset.info.sha256 == session.info.sha256
        yield "Unsaved changes" if session.dirty else ("Source unchanged" if same else "Source changed")
        yield f"SLAI worker: {session.worker_state()[1]}"


WORKSPACE = Simulation(
    "simulation", "Simulation",
    panels={
        "scenario": (LEFT, "Simulate"), "outliner": (LEFT, "Scene Outliner"),
        "properties": (RIGHT, "Properties"), "replay": (BOTTOM, "Timeline / Replay"),
        "metrics": (BOTTOM, "Metrics"), "console": (BOTTOM, "Console"),
    },
    sizes=(316, 374, 162),
    side_columns=frozenset({LEFT, RIGHT}),
    commands=("run", "pause", "step", "reset"),
    heights=(430, 315),
    arrangement=2,
    header="tools",
)
