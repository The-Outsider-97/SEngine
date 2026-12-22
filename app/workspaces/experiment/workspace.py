"""Repeatable measurements of controllers and parameters."""

from dataclasses import dataclass

from ..workspace import BOTTOM, LEFT, RIGHT, Workspace


@dataclass(frozen=True)
class Experiments(Workspace):
    def status(self, session):
        runner = session.studio.runner
        yield f"Experiment {runner.status.state}" if runner else "No experiment running"
        yield f"{len(session.studio.experiments)} saved"
        yield f"SLAI lab: {session.studio.worker_text()}"


WORKSPACE = Experiments(
    "experiment", "Experiment",
    panels={
        "trial": (LEFT, "Experiment Setup"), "findings": (RIGHT, "Saved Experiments"),
        "results": (BOTTOM, "Results"), "console": (BOTTOM, "Console"),
    },
    sizes=(330, 390, 250),
    side_columns=frozenset({LEFT, RIGHT}),
    commands=("trial", "trial_stop"),
    header="title",
    lab=True,
)
