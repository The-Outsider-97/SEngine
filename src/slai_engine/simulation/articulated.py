"""A recorded run in which the joints of the rig are physical.

This is not animation: gravity, contacts and effort decide how far a joint comes. With motors, each
joint has an ideal position servo that follows the active clip, or holds its pose when no clip moves
it. Springy joints, such as antennas and tails, give way to what the rest of the model does and swing
back. Without motors the joints swing freely.
"""

import numpy as np

from .. import _native as native
from ..domain.contracts.environment import Limit
from ..domain.contracts.world import metres
from ..rigging.animation import Player, clip_of
from ..utils.engine_errors import EngineError
from .run import PUSH, PUSH_SECONDS, Run, surroundings, thin
from .scene import build, compile_scene, matrix

BANDWIDTH = 25.0  # rad/s of the servos
SPRINGY = 12.0, 0.15  # rad/s of a springy joint, and its damping as a part of what stops it without swinging
EFFORT = 1e4  # N m or N, more than any joint of a supported scene should need


class Articulated(Run):
    needs_joints = True

    def _clip(self, info):
        return clip_of(info.rig)

    def _scene(self):
        return compile_scene(self.asset)

    def _config(self):
        return surroundings(self.settings)

    def _extra(self):
        """Further values of the native bodies by part."""
        return {i: {"wing": 1.0} for i, p in enumerate(self.parts)
                if self.settings.air and p.mass and thin(p.shape, p.half, p.hull)}

    def _pushed(self, part):
        return part.kind == "free"

    def _loose(self):
        return self.settings.motors == "off"

    def _at(self, tick):
        """The time of the clip that the motors should reach with the next tick."""
        return min((tick + 1) * self.settings.dt, self.player.duration)

    def _eased(self, tick, part, target):
        return target

    def _servo(self, i, inertia, driven):
        springy = self.settings.motors == "springy" and self.parts[i].object not in driven
        speed, damped = SPRINGY if springy else (BANDWIDTH, 1.0)
        return min(1e6, inertia * speed**2), min(1e6, 2 * damped * inertia * speed)

    def _tune(self, inertia, driven):
        self.gains = {i: self._servo(i, inertia[i], driven) for i in self.joints}

    def _build(self, info, clip):
        clip = self._clip(info)
        self.player = Player(info, clip=clip)
        scene = self.scene = self._scene()
        self.parts = scene.parts
        config = self._config()
        self.substeps = config.substeps
        self.world, self.handles, _ = build(scene.parts, config=config, extra=self._extra())
        self.names = {h.slot: p.object for h, p in zip(self.handles, scene.parts)}
        self.moves = [p.kind != "static" for p in scene.parts]
        self.joints = [i for i, p in enumerate(scene.parts) if p.joint]
        if self.needs_joints and not self.joints:
            raise EngineError("validation", reason="run_joints")
        place = {m.object: m for m in scene.mounts}
        mounts = [place[oid] for oid in self.order]
        self.carrier = np.array([-1 if m.part is None else m.part for m in mounts])
        self.follow = np.array([matrix(m.position, m.rotation) for m in mounts])
        # Prismatic values of the document in metres.
        rig = {j.object: j for j in info.rig.joints} if info.rig else {}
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
        self._tune(inertia, driven)
        rng = np.random.default_rng(self.settings.seed)
        self.pushes = []
        for handle, part in zip(self.handles, scene.parts):
            if self._pushed(part):
                turn, strength = rng.uniform(0, 2 * np.pi), rng.uniform(*PUSH)
                force = min(1e4, part.mass * strength)
                self.pushes.append(native.Force(handle, (force * np.cos(turn), force * np.sin(turn), 0.0)))

    @staticmethod
    def _girth(part):
        return part.half, part.hull

    def limits(self):
        if self._loose():
            return ()
        return tuple(Limit(name=self.parts[i].name[:80], unit="N m" if self.parts[i].kind == "hinge" else "N", most=EFFORT)
                     for i in self.joints)[:64]

    def _record(self, snapshot, elapsed):
        self.values.append(snapshot.joints()[self.sort])
        self.work += self.settings.dt * float(np.abs(self.values[-1][:, 1] * self.values[-1][:, 2]).sum())
        self.trail.update(self.values[-1].tobytes())
        super()._record(snapshot, elapsed)

    def _matrices(self, snapshot):
        return snapshot.matrices().reshape(-1, 4, 4)[self.sort]

    def reset(self):
        self.values = []
        super().reset()  # also starts the measured work from zero

    def _forces(self, tick):
        return list(self.pushes) if tick * self.settings.dt < PUSH_SECONDS else []

    def _commands(self, tick):
        forces = self._forces(tick)
        if self._loose():
            return forces, [], []
        wanted = self.player.evaluate(self._at(tick))[2]
        drives = []
        for i in self.joints:
            part = self.parts[i]
            target = self._eased(tick, part, min(part.upper, max(part.lower, wanted[part.object] * self.scales[i])))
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
    from .acting import Acting  # it builds on this module

    return {"auto": Acting, "articulated": Articulated}.get(settings.scenario, Run)(asset, settings)
