"""What a task looked like: every native tick of an episode, ready to show again."""

from dataclasses import dataclass

import numpy as np

from ..training.environment_adapter import score
from .tasks import TASKS, make


@dataclass(frozen=True)
class Solid:
    """One simulated collider. `size` holds full edge lengths or diameters in metres."""

    name: str
    shape: str
    size: tuple


@dataclass(frozen=True)
class Recording:
    """Poses per tick. `solids` follows the order of the matrices."""

    parameters: object
    seed: int
    solids: tuple
    frames: np.ndarray  # (ticks + 1, solids, 4, 4)
    goal: float | None  # the target line of the drop task
    score: object
    title: str = ""
    marks: tuple = ()  # first tick of every decision

    @property
    def tick(self):
        return TASKS[self.parameters.task].environment.timestep

    @property
    def seconds(self):
        return (len(self.frames) - 1) * self.tick


def solids(task):
    out = []
    for pose in task.snap.poses:
        c = pose.component
        size = (2 * c.size[0],) * 3 if c.shape == "sphere" else tuple(2 * v for v in c.size)
        out.append(Solid(c.instance, c.shape, size))
    return tuple(out)


def poses(task):
    """World matrices of the solids at this tick."""
    return np.array(task.snap.matrices(), float).reshape(-1, 4, 4)


def goal_line(task):
    """The drop task aims at a line on the floor. The arm's target is a body of its world."""
    return task.goal if task.environment.id == "drop-target" else None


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
