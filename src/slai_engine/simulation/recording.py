"""What a task looked like: every native tick of an episode, ready to show again."""

from dataclasses import dataclass

import numpy as np

from ..training.environment_adapter import score
from .tasks import environment_of, make


@dataclass(frozen=True)
class Solid:
    """One simulated collider. `size` holds full edge lengths or diameters in metres."""

    name: str
    shape: str
    size: tuple
    hull: tuple = ()


@dataclass(frozen=True)
class Recording:
    """Poses per tick. `solids` follows the order of the matrices."""

    parameters: object
    seed: int
    solids: tuple
    frames: np.ndarray  # (ticks + 1, solids, 4, 4)
    goal: object  # x of the target line in the drop task, or the target point of a user-defined task
    score: object
    title: str = ""
    marks: tuple = ()  # first tick of every decision

    @property
    def tick(self):
        return environment_of(self.parameters).timestep

    @property
    def seconds(self):
        return (len(self.frames) - 1) * self.tick


def solids(task):
    out = []
    for pose in task.snap.poses:
        c = pose.component
        size = (2 * c.size[0],) * 3 if c.shape == "sphere" else tuple(2 * v for v in c.size)
        out.append(Solid(c.instance, c.shape, size, tuple(c.hull)))
    return tuple(out)


def poses(task):
    """World matrices of the solids at this tick."""
    return np.array(task.snap.matrices(), float).reshape(-1, 4, 4)


def goal_line(task):
    """The drop task aims at a line on the floor, a user-defined one at a point. The arm's target is a body."""
    if task.settings.task == "authored":
        return task.target if task.plan.tip else None
    return task.goal if task.settings.task == "drop-target" else None


def record(parameters, seed, actions, title=""):
    """Run recorded actions again and keep every tick."""
    task = make(parameters)
    task.reset(seed)
    frames, marks, total = [poses(task)], [], 0.0
    task.watch = lambda t: frames.append(poses(t))
    for action in actions:
        marks.append(len(frames) - 1)
        total += task.step(action)[0]
    return Recording(parameters=parameters, seed=seed, solids=solids(task), frames=np.array(frames),
                     goal=goal_line(task), score=score(task, total) if task.done else None, title=title,
                     marks=tuple(marks))


def preview(parameters, seed):
    """The start of an episode, before anything moves."""
    return record(parameters, seed, ())
