"""A recorded run in which the joints of the rig are physical.

This is not animation: gravity, contacts and effort decide how far a joint comes. With motors, each
joint has an ideal position servo that follows the active clip, or holds its pose when no clip moves
it. Springy joints, such as antennas and tails, give way to what the rest of the model does and swing
back. Without motors the joints swing freely.
"""

import numpy as np

from .. import _native as native
from ..domain.contracts.world import metres
from ..rigging.animation import Player, clip_of
from ..utils.engine_errors import EngineError
from .run import PUSH, PUSH_SECONDS, Run, surroundings, thin
from .scene import build, compile_scene, matrix

BANDWIDTH = 25.0  # rad/s of the servos
SPRINGY = 12.0, 0.15  # rad/s of a springy joint, and its damping as a part of what stops it without swinging
EFFORT = 1e4  # N m or N, more than any joint of a supported scene should need


class Articulated(Run):
    def _build(self, info, clip):
        clip = clip_of(info.rig)
        self.player = Player(info, clip=clip)
        scene = self.scene = compile_scene(self.asset)
        wings = {i: {"wing": 1.0} for i, p in enumerate(scene.parts)
                 if self.settings.air and p.mass and thin(p.shape, p.half, p.hull)}
        self.world, self.handles, _ = build(scene.parts, config=surroundings(self.settings), extra=wings)
        self.parts = scene.parts
        self.names = {h.slot: p.object for h, p in zip(self.handles, scene.parts)}
        self.moves = [p.kind != "static" for p in scene.parts]
        self.joints = [i for i, p in enumerate(scene.parts) if p.joint]
        if not self.joints:
            raise EngineError("validation", reason="run_joints")
        place = {m.object: m for m in scene.mounts}
        mounts = [place[oid] for oid in self.order]
        self.carrier = np.array([-1 if m.part is None else m.part for m in mounts])
        self.follow = np.array([matrix(m.position, m.rotation) for m in mounts])
        # Prismatic values of the document in metres.
        rig = {j.object: j for j in info.rig.joints}
        unit = metres(1, info.unit)
        self.scales = {}
        for i in self.joints:
            part, source = scene.parts[i], rig[scene.parts[i].object]
            stretch = np.linalg.norm(np.reshape(next(
                s.world_si for s in self.asset.index.surfaces if s.id == part.object), (4, 4))[:3, 0])
            self.scales[i] = unit * stretch if source.kind == "prismatic" else 1.0
        self.world.start()
        snap = self.world.snapshot()
        rows = [h.slot for h in snap.ids()]
        self.sort = [rows.index(h.slot) for h in self.handles]
        inertia = snap.joints()[self.sort, 3]
        self.world.stop()
        driven = {t.object for t in clip.tracks if t.property == "joint"} if clip else set()
        self.gains = {}
        for i in self.joints:
            springy = self.settings.motors == "springy" and scene.parts[i].object not in driven
            speed, damped = SPRINGY if springy else (BANDWIDTH, 1.0)
            self.gains[i] = min(1e6, inertia[i] * speed**2), min(1e6, 2 * damped * inertia[i] * speed)
        rng = np.random.default_rng(self.settings.seed)
        self.pushes = []
        for handle, part in zip(self.handles, scene.parts):
            if part.kind == "free":
                turn, strength = rng.uniform(0, 2 * np.pi), rng.uniform(*PUSH)
                force = min(1e4, part.mass * strength)
                self.pushes.append(native.Force(handle, (force * np.cos(turn), force * np.sin(turn), 0.0)))

    def _record(self, snapshot, elapsed):
        self.values.append(snapshot.joints()[self.sort])
        self.trail.update(self.values[-1].tobytes())
        super()._record(snapshot, elapsed)

    def _matrices(self, snapshot):
        return snapshot.matrices().reshape(-1, 4, 4)[self.sort]

    def reset(self):
        self.values = []
        super().reset()

    def _commands(self, tick):
        forces = self.pushes if tick * self.settings.dt < PUSH_SECONDS else []
        if self.settings.motors == "off":
            return forces, [], []
        time = min((tick + 1) * self.settings.dt, self.player.duration)
        wanted = self.player.evaluate(time)[2]
        drives = []
        for i in self.joints:
            part = self.parts[i]
            target = min(part.upper, max(part.lower, wanted[part.object] * self.scales[i]))
            drives.append(native.Drive(self.handles[i], target, *self.gains[i], EFFORT))
        return forces, [], drives

    def joint(self, tick, oid):
        """(value, rate, effort) of a joint at a recorded tick, or None."""
        row = next((i for i in self.joints if self.parts[i].object == oid), None)
        return None if row is None else tuple(float(v) for v in self.values[tick][row, :3])

    def matrices(self, tick):
        pose = self.follow.copy()
        held = self.carrier >= 0
        pose[held] = self.frames[tick][self.carrier[held]] @ self.follow[held]
        return pose

    def colliders(self, tick):
        return [(p.shape, self.frames[tick][i], 2 * np.array(p.half), np.array(p.hull) if p.hull else None)
                for i, p in enumerate(self.parts)]


def run_of(asset, settings):
    """The run that a scenario asks for."""
    return (Articulated if settings.scenario == "articulated" else Run)(asset, settings)
