"""Recorded episodes. Seed and actions define one completely, so replay can prove it."""

from random import Random

from ..domain.contracts.environment import scenario_hash
from ..domain.contracts.training import Evaluation
from ..simulation.tasks import make, replay
from ..utils.engine_errors import EngineError
from .environment_adapter import score


def drive(task, choose):
    """Finish the running episode with `choose(task)` and return (score, actions)."""
    total = 0.0
    while not task.done:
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
    """Measure a comparison controller on exactly the seeds a policy is judged on."""
    task = make(parameters)
    scores = []
    for seed in seeds:
        gate()
        task.reset(seed)
        scores.append(drive(task, chooser(controller, seed))[0])
    return Evaluation(controller=controller, split=split, scenario=task.scenario, scores=tuple(scores))


def verify(parameters, seed, actions, expected):
    """Run an episode again from its seed and actions. True only for the identical final state."""
    task, digests = replay(parameters, seed, actions)
    return scenario_hash(task.environment, parameters) == task.scenario and digests[-1] == expected
