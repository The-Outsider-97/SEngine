"""Bounded command logs are independent of process-local handles."""

from random import Random
from .scenario import drop, execute, observation


def seeded_actions(seed, count):
    if type(count) is not int or not 1 <= count <= 10000:
        raise ValueError("replay length")
    rng = Random(seed)
    return tuple(rng.randrange(3) for _ in range(count))


def replay(seed, actions):
    if type(actions) is not tuple or not 1 <= len(actions) <= 10000:
        raise ValueError("replay length")
    world = drop(seed)
    world.start()
    return tuple(
        observation(execute(world, world.snapshot().stamp, i)) for i in actions
    )
