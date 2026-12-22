"""Editor workspaces in tab order."""

from .experiment.workspace import WORKSPACE as EXPERIMENT
from .game.workspace import WORKSPACE as GAME
from .rigging.workspace import WORKSPACE as RIGGING
from .scene.workspace import WORKSPACE as SCENE
from .simulation.workspace import WORKSPACE as SIMULATION
from .training.workspace import WORKSPACE as TRAINING

ALL = (SCENE, RIGGING, SIMULATION, TRAINING, GAME, EXPERIMENT)
OPEN = {w.name: w for w in ALL if w.unavailable is None}
