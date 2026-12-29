"""What a result rests on besides the controller: help from outside, limits, contacts, timing and work."""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..domain.contracts.environment import Conditions, Limit
from .tasks import ENGINE, make


def solver(grip):
    """The native solver, as `core/src/physics/physics.cpp` sets it."""
    return f"{ENGINE}, Newton, 50 iterations, {'implicitfast' if grip else 'Euler'}"


def common(grip, timestep, substeps):
    return dict(contact="elliptic" if grip else "pyramidal", solver=solver(grip), timestep=timestep, substeps=substeps)


@lru_cache(64)
def conditions(parameters):
    """The physics that a task with these parameters has."""
    task = make(parameters)
    e = task.environment
    values = common(False, e.timestep, e.substeps)
    if parameters.task == "drop-target":
        return Conditions(**values, actuators=(Limit(name="side force", unit="N", most=parameters.force),))
    if parameters.task == "arm-reach":
        return Conditions(**values, noise=parameters.noise, actuators=tuple(
            Limit(name=n, unit="N m", most=t * parameters.torque) for n, t in zip(task.JOINTS, task.TORQUE)))
    plan, d = task.plan, task.plan.definition
    parts, helped, limits = plan.scene.parts, [], []

    def limit(i, most):
        return Limit(name=parts[i].name, unit="N m" if parts[i].kind == "hinge" else "N", most=most)

    for i, b, mass, _ in task.held:
        name = plan.title(b.body)
        if b.torque:
            helped.append(f"a torque of up to {b.torque:g} N m keeps {name} upright"
                          + (" and in its direction" if b.heading else ""))
        if b.lift:
            helped.append(f"a force of up to {min(b.lift, mass * parameters.gravity):.4g} N carries {name}")
    for (i, _), (_, _, most) in zip(plan.motors, task.gains):
        limits.append(limit(i, most))
    limits += [limit(i, 1e4) for i, *_ in task.others]
    for i, t in plan.thrusters:
        limits += [Limit(name=f"{plan.title(t.body)}, push", unit="N", most=min(1e4, t.force * parameters.strength))] if t.axes else []
        limits += [Limit(name=f"{plan.title(t.body)}, turn", unit="N m", most=min(1e4, t.torque * parameters.strength))] if t.turns else []
    return Conditions(**{**values, **common(d.grip, e.timestep, e.substeps)}, help=tuple(helped),
                      wing=d.air.gain if d.air and d.air.wings else None, actuators=tuple(limits),
                      noise=parameters.noise, latency=parameters.latency)


@dataclass(frozen=True)
class Work:
    """Energy of one episode in joules, summed over the ticks. Pushing and braking both count."""

    motors: float  # and thrusters
    help: float

    def __add__(self, other):
        return Work(self.motors + other.motors, self.help + other.help)


def power(snapshot, forces, slots):
    """Watts of external `forces` at the state of a snapshot. `slots` finds the row of a body."""
    if not forces:
        return 0.0
    speeds, spins, frames = snapshot.velocities(), snapshot.spins(), snapshot.matrices()
    out = 0.0
    for f in forces:
        row = slots[f.body.slot]
        turn = np.reshape(frames[row], (4, 4))[:3, :3] if f.own else np.eye(3)
        out += abs(float(np.dot(turn @ f.newtons, speeds[row]) + np.dot(turn @ f.torque, spins[row][:3])))
    return out


def work(parameters, seed, actions):
    """Repeat an episode and measure the work of its motors and of the help from outside."""
    task = make(parameters)
    task.reset(seed)
    dt, total = task.environment.timestep, [0.0, 0.0]
    balanced = getattr(task, "balanced", None)

    def tick(now):
        snap = now.snap
        joints = snap.joints()
        total[0] += dt * float(np.abs(joints[:, 1] * joints[:, 2]).sum())
        if balanced and (now.held or now.push):
            slots = {h.slot: n for n, h in enumerate(snap.ids())}
            total[0] += dt * power(snap, now.pushed(), slots)
            total[1] += dt * power(snap, now.assistance(), slots)

    task.watch = tick
    for action in actions:
        task.step(action)
    if not all(map(math.isfinite, total)):
        raise ValueError("work")
    return Work(*total)
