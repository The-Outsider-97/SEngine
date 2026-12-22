"""Rounds that a person, a policy or the reference controller plays."""

from dataclasses import dataclass

from ..workspace import BOTTOM, LEFT, RIGHT, Workspace


@dataclass(frozen=True)
class Game(Workspace):
    def status(self, session):
        now = session.studio.round
        yield f"Round {now.state}" if now else "No round yet"
        yield f"Finished rounds: {len(session.studio.rounds or ())}"
        yield f"SLAI lab: {session.studio.worker_text()}"


WORKSPACE = Game(
    "game", "Game",
    panels={
        "match": (LEFT, "Round Setup"), "scorecard": (RIGHT, "Scorecard"),
        "rounds": (BOTTOM, "Rounds"), "console": (BOTTOM, "Console"),
    },
    sizes=(330, 390, 250),
    side_columns=frozenset({LEFT, RIGHT}),
    commands=("round", "round_pause", "round_stop", None, "advise", "accept"),
    header="title",
    lab=True,
)
