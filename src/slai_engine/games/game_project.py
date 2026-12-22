"""Key bindings and results that belong to a project."""

import threading

from ..domain.contracts.behavior import Binding, Bindings, Game
from ..projects.records import Records
from ..simulation.tasks import TASKS
from ..utils.engine_errors import EngineError

ROUNDS = 200
DEFAULT = {
    "arm-reach": {"Q": "shoulder.up", "A": "shoulder.down", "W": "elbow.up", "S": "elbow.down", "E": "wrist.up",
                  "D": "wrist.down", "X": "hold"},
    "drop-target": {"Left": "left", "Right": "right", "A": "left", "D": "right"},
}


def checked(bindings):
    """Only actions that the task really has can be bound."""
    known = {a.name for a in TASKS[bindings.task].environment.actions}
    if any(b.action not in known for b in bindings.keys):
        raise EngineError("validation")
    return bindings


def standard(task):
    return checked(Bindings(task=task, keys=tuple(Binding(key=k, action=a) for k, a in DEFAULT[task].items())))


class GameProject:
    """Reads and writes `game/play.json`."""

    def __init__(self, root, project):
        self.records = Records(root, "game", Game)
        self._lock = threading.RLock()  # keys come from the interface, rounds from its background thread
        self.game = self.records.load("play") if "play" in self.records.names() else Game(project=project)
        if self.game.project != project:
            raise EngineError("project")

    def bindings(self, task):
        return next((b for b in self.game.bindings if b.task == task), None) or standard(task)

    def _save(self, **values):
        self.game = self.records.save("play", Game.model_validate({**self.game.__dict__, **values}))

    def bind(self, bindings):
        with self._lock:
            others = tuple(b for b in self.game.bindings if b.task != bindings.task)
            self._save(bindings=(*others, checked(bindings)))

    def add(self, played):
        """Keep the newest rounds."""
        with self._lock:
            self._save(rounds=(*self.game.rounds, played)[-ROUNDS:])

    def best(self, task):
        rounds = [r for r in self.game.rounds if r.parameters.task == task and r.score.success]
        return min(rounds, default=None, key=lambda r: (r.score.decisions, -r.score.reward))
