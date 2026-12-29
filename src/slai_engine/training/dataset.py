"""Recorded episodes. Seed and actions define one completely, so replay can prove it."""

import platform
from functools import lru_cache
from pathlib import Path
from random import Random

import numpy

from .. import _native
from ..domain.contracts.training import Build, Evaluation
from ..simulation.tasks import make
from ..utils.engine_errors import EngineError
from ..utils.engine_helpers import digest
from .environment_adapter import score

TOLERANCE = 1e-6  # metres and reward units, for results of another build
CODES = "0123456789abcdefghijklmnopqrstuv"  # one character per action


def drive(task, choose, gate=lambda: None):
    """Finish the running episode with `choose(task)` and return (score, actions)."""
    total = 0.0
    while not task.done:
        gate()
        total += task.step(choose(task))[0]
    return score(task, total), tuple(task.actions)


def chooser(controller, seed):
    """Comparison controllers. They need no agent and never learn."""
    if controller == "reference":
        return lambda task: task.reference()
    if controller != "random":
        raise EngineError("validation")
    rng = Random(seed)
    return lambda task: rng.choice([i for i, ok in enumerate(task.mask()) if ok])


def baseline(parameters, controller, split, seeds, gate=lambda: None):
    """Measure a comparison controller on exactly the seeds a policy is judged on.

    `gate` runs before every decision, so a pause, a stop or a deadline takes effect inside an episode.
    """
    task = make(parameters)
    scores = []
    for seed in seeds:
        task.reset(seed)
        scores.append(drive(task, chooser(controller, seed), gate)[0])
    return Evaluation(controller=controller, split=split, scenario=task.scenario, scores=tuple(scores))


def repeat(parameters, seed, actions, gate=lambda: None):
    """Simulate recorded actions again. The score of the finished episode, or None if they do not finish one."""
    try:
        task = make(parameters)
        task.reset(seed)
        total = 0.0
        for action in actions:
            gate()
            total += task.step(action)[0]
    except (ValueError, _native.Conflict):
        return None  # more actions than the episode has, or one that is not legal
    return score(task, total) if task.done else None


def judge(expected, found, same_build=True):
    """"exact", "ending", "equivalent" or "different".

    Exact means the same trajectory bit for bit. Ending is all that a record from before
    trajectories had fingerprints can prove: the same score and the same final state, bit for bit.
    Equivalent is only offered to a result of another build: the same decisions and ending, with
    numbers inside `TOLERANCE`.
    """
    if found is None:
        return "different"
    if expected.trajectory is None:  # recorded before trajectories had fingerprints
        found = found.model_copy(update={"trajectory": None})
    if found == expected:
        return "exact" if expected.trajectory else "ending"
    if same_build:
        return "different"
    close = all(abs(getattr(found, k) - getattr(expected, k)) <= TOLERANCE for k in ("reward", "distance"))
    same = all(getattr(found, k) == getattr(expected, k) for k in ("seed", "outcome", "success", "decisions"))
    return "equivalent" if same and close else "different"


def verify(parameters, actions, expected, gate=lambda: None):
    """Repeat an episode from its seed and actions. True only for the identical trajectory and score."""
    return judge(expected, repeat(parameters, expected.seed, actions, gate)) == "exact"


def packed(actions):
    """Actions as compact text for records and messages."""
    return "".join(CODES[a] for a in actions)


def unpacked(text):
    return tuple(int(c, 32) for c in text)


@lru_cache(1)
def build():
    """Identity of the running program."""
    return Build(platform=f"{platform.system()} {platform.machine()}", numpy=numpy.__version__,
                 native=digest(Path(_native.__file__).read_bytes()))
