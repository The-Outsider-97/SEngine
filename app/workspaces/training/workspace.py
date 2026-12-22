"""Governed training of policies in native task worlds."""

from dataclasses import dataclass

from ..workspace import BOTTOM, LEFT, RIGHT, Workspace


@dataclass(frozen=True)
class Training(Workspace):
    def status(self, session):
        studio = session.studio
        now = studio.trainer.progress if studio.trainer else None
        yield f"Training {now.state}" if now else "No training job yet"
        yield "Training allowed" if studio.allowed else "Training blocked"
        yield f"SLAI lab: {studio.worker_text()}"


WORKSPACE = Training(
    "training", "Training",
    panels={
        "lesson": (LEFT, "Training Setup"), "policies": (RIGHT, "Policies"),
        "learning": (BOTTOM, "Learning"), "console": (BOTTOM, "Console"),
    },
    sizes=(330, 390, 250),
    side_columns=frozenset({LEFT, RIGHT}),
    commands=("train", "train_pause", "train_save", "train_stop"),
    header="title",
    lab=True,
)
