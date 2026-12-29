"""The automatic run: any scene can be simulated, and an action says what its model does.

The joints of the rig are physical, as in an articulated run, and a scene without joints works as well.
A clip plays over and over. A model that moves freely can get help from outside, which a real creature
does not get: a torque that keeps it upright, and a force that carries its weight.
"""

import math

import numpy as np

from .. import _native as native
from ..domain.contracts.simulation import HOLD, LOOSE, PUSH
from ..rigging.animation import clip_of
from ..utils.engine_errors import EngineError
from .articulated import BANDWIDTH, Articulated
from .authored import GEAR
from .conditions import power
from .run import surroundings
from .scene import carried, compile_scene, matrix, motion

DENSITY = 1000.0  # kg/m³ of a solid without a mass, as in a new task
UPRIGHT = 16.0  # rad/s, how fast the help brings a model upright
FIRM = 1.5  # the largest torque of that help, as a part of what the weight can turn at the height of the model
SOLVER = 480  # solver steps in a second. Strong legs with light feet shake with fewer
EASE = 0.3  # seconds in which a clip takes over from the pose of the scene
PLAIN = 0.3  # radians that a joint swings in a clip that is plain to see
SOLE = 0.08  # a limb that ends within this part of the height above the lowest point carries the model


def moving_clips(info):
    """The clips that move something, the active one first."""
    if info.rig is None:
        return []
    return sorted((c for c in info.rig.clips if c.tracks), key=lambda c: c.id != info.rig.active)


def actions(info):
    """Every action that a document offers, as (name, value)."""
    names, joints = set(), info.rig is not None and any(j.kind != "fixed" for j in info.rig.joints)
    out = []
    for clip in moving_clips(info) if joints else ():
        name, n = clip.name or "Clip", 2
        while name in names:
            name, n = f"{clip.name or 'Clip'} {n}", n + 1
        names.add(name)
        out.append((name, clip.id.hex))
    if joints:
        out += [("Hold its pose", HOLD), ("Go limp", LOOSE)]
    dynamic = any(o.component and o.component.body and o.component.body.dynamic for o in info.objects)
    if dynamic or not joints:
        out.append(("Get a push", PUSH))
    if not joints:
        out.append(("Just gravity", HOLD))
    return out


def first_action(info):
    """What a run shows when nobody chose: the active clip, or the next one when that hardly moves a joint."""
    revolute = {j.object for j in info.rig.joints if j.kind == "revolute"} if info.rig else set()
    offered = [value for _, value in actions(info)]
    for clip in moving_clips(info):
        swings = [np.ptp([k.value[0] for k in t.keys]) for t in clip.tracks if t.property == "joint" and t.object in revolute]
        if clip.id.hex in offered and (not swings or max(swings) >= PLAIN):
            return clip.id.hex
    return offered[0]


def creature(info):
    """The object that moves freely and has limbs on joints, or None. Help from outside acts on it."""
    joints = {j.object for j in info.rig.joints if j.kind != "fixed"} if info.rig else set()
    parents = {o.id: o.parent for o in info.objects}

    def above(oid):
        while (oid := parents[oid]) is not None:
            yield oid

    dynamic = [o for o in info.objects if o.component and o.component.body and o.component.body.dynamic]
    for obj in dynamic:
        if not joints.intersection((obj.id, *above(obj.id))) and any(obj.id in above(j) for j in joints):
            return obj
    return None


def resolved(info, settings, tasks=()):
    """The settings with every automatic choice made. Tasks of the same document say how heavy it is and what help it gets."""
    if settings.scenario != "auto":
        return settings
    offered = [value for _, value in actions(info)]
    action = settings.action if settings.action in offered else first_action(info)
    tasks = [t for t in tasks if t.document == info.document]
    density, support = settings.density, settings.support
    if density is None:
        # A task that plays clips was made for this model. A task as it was first made has the usual density.
        known = {t.density for t in tasks if t.clip or t.moves} or {t.density for t in tasks}
        density = known.pop() if len(known) == 1 else DENSITY
    if support == "auto":
        support = "none" if action in (LOOSE, PUSH) else "upright"
        for task in tasks:
            used = {c.hex for c in (task.clip, *(m.clip for m in task.moves)) if c is not None}
            if action in used and any(b.lift for b in task.balance):
                support = "carry"
    return settings.model_copy(update=dict(action=action, density=density, support=support))


class Acting(Articulated):
    needs_joints = False

    def __init__(self, asset, settings):
        super().__init__(asset, resolved(asset.info, settings))

    def _clip(self, info):
        action = self.settings.action
        return None if action in (HOLD, LOOSE, PUSH) else clip_of(info.rig, next(
            c.id for c in info.rig.clips if c.id.hex == action))

    def _scene(self):
        scene = compile_scene(self.asset, self.settings.density)
        if not any(p.mass for p in scene.parts):
            raise EngineError("validation", reason="run_still")
        return scene

    def _config(self):
        config = surroundings(self.settings)
        config.substeps = max(config.substeps, math.ceil(SOLVER / self.settings.rate))
        return config

    def _pushed(self, part):
        return self.settings.action == PUSH and part.kind == "free"

    def _extra(self):
        """The joints of a leg are as strong as what stands on it needs, and heavy like a geared motor."""
        self.rest_ = []
        for p in self.parts:
            pose = matrix(p.position, p.rotation) @ (motion(p, p.value) if p.joint else np.eye(4))
            self.rest_.append(pose if p.parent is None else self.rest_[p.parent] @ pose)
        self.models = sorted({self._root(i) for i, p in enumerate(self.parts) if p.joint
                              and self.parts[self._root(i)].kind == "free"})
        self.loads = {k: carried(self.parts, k) for i in self.models for k in self._legs(i)}
        out = super()._extra()
        for i, load in self.loads.items():
            out.setdefault(i, {})["armature"] = min(1e5, GEAR * load)
        return out

    def _tune(self, inertia, driven):
        self.gains = {}
        for i in self.joints:
            load = self.loads.get(i)
            if load is None:
                self.gains[i] = self._servo(i, inertia[i], driven)
            else:
                load, room = max(load, inertia[i]), inertia[i] * self.substeps / self.settings.dt
                self.gains[i] = min(1e6, load * BANDWIDTH**2), min(1e6, 2 * load * BANDWIDTH, room)
        self.help = [(i, *self._weigh(i)) for i in self.models] if self.settings.support != "none" else []

    def _root(self, i):
        while self.parts[i].parent is not None:
            i = self.parts[i].parent
        return i

    def _corners(self, i):
        p = self.parts[i]
        points = np.array(p.hull) if p.hull else np.array(p.half) * (np.indices((2, 2, 2)).reshape(3, -1).T * 2 - 1)
        return points @ self.rest_[i][:3, :3].T + self.rest_[i][:3, 3]

    def _heights(self, body):
        return {i: self._corners(i)[:, 2] for i, p in enumerate(self.parts) if p.shape != "none" and self._root(i) == body}

    def _legs(self, body):
        """Joints between a body and the limbs that reach the lowest point of the model."""
        found = self._heights(body)
        low, high = min(z.min() for z in found.values()), max(z.max() for z in found.values())
        out = set()
        for i, z in found.items():
            if z.min() <= low + SOLE * (high - low):
                while i is not None:
                    if self.parts[i].joint:
                        out.add(i)
                    i = self.parts[i].parent
        return out

    def _weigh(self, body):
        """Mass of a model, its inertia about its body, and the largest torque that keeps it upright."""
        at, mass, turning = self.rest_[body][:3, 3], 0.0, 0.0
        for i, p in enumerate(self.parts):
            if p.mass and self._root(i) == body:
                size = max((math.hypot(*q) for q in p.hull), default=max(p.half)) if p.hull else max(p.half)
                mass += p.mass
                turning += p.mass * (float(np.sum((self.rest_[i][:3, 3] - at) ** 2)) + 0.4 * size**2)
        low = min(z.min() for z in self._heights(body).values())
        return mass, turning, FIRM * mass * abs(self.settings.gravity) * max(0.01, float(at[2] - low))

    def _forces(self, tick):
        out = super()._forces(tick)
        if not self.help:
            return out
        snap, before = self.world.snapshot(), len(out)
        frames, spins = self._matrices(snap), snap.spins()[self.sort]
        for i, mass, turning, limit in self.help:
            up = (frames[i] @ np.linalg.inv(self.rest_[i]))[:3, 2]
            lean = np.cross(up, (0.0, 0.0, 1.0))
            size = float(np.linalg.norm(lean))
            angle = math.atan2(size, up[2])
            lean = lean * angle / size if size > 1e-9 else np.array((angle, 0.0, 0.0))
            torque = turning * (UPRIGHT**2 * lean - 2 * UPRIGHT * np.asarray(spins[i])[:3])
            torque[2] = 0.0
            torque *= 1 / max(1.0, float(np.linalg.norm(torque)) / max(limit, 1e-9))
            lift = mass * -self.settings.gravity if self.settings.support == "carry" else 0.0
            out.append(native.Force(self.handles[i], (0.0, 0.0, min(1e4, max(-1e4, lift))),
                                    tuple(float(min(1e4, max(-1e4, t))) for t in torque)))
        self.help_work += self.settings.dt * power(snap, out[before:], {h.slot: n for n, h in enumerate(snap.ids())})
        return out

    def helped(self):
        out = []
        for i, mass, _, limit in self.help:
            name = self.parts[i].name[:60]
            out.append(f"a torque of up to {limit:.4g} N m keeps {name} upright")
            if self.settings.support == "carry":
                out.append(f"a force of {min(1e4, mass * abs(self.settings.gravity)):.4g} N carries {name}")
        return tuple(out[:16])

    def _loose(self):
        return self.settings.action == LOOSE

    def _at(self, tick):
        length = self.player.duration
        return (tick + 1) * self.settings.dt % length if length else 0.0

    def _eased(self, tick, part, target):
        share = min(1.0, (tick + 1) * self.settings.dt / EASE)
        return part.value + share * (target - part.value)
