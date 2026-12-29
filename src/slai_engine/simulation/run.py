"""One recorded physics run of a compiled document. It never writes to the document."""

from dataclasses import astuple, dataclass
from functools import cached_property
from hashlib import sha256
from time import perf_counter_ns

import numpy as np

from .. import _native as native
from ..domain.contracts.environment import Conditions
from ..domain.contracts.simulation import RunSettings
from ..geometry.tessellation import euler
from ..rigging.animation import Player, clip_of
from ..utils.engine_errors import EngineError
from .conditions import common
from .solids import outline

RECORD_LIMIT = 256 << 20  # bytes of recorded poses and measurements
EVENT_LIMIT = 100_000  # recorded contacts. Later ones are only counted
POINT_LIMIT = 500_000  # recorded contact points, 40 bytes each. Later ticks only count them
TICK_BYTES = 480  # one tick beside its poses
AIR = (1.204, 1.8e-5)  # kg/m³ and Pa s at 20 °C
PUSH_SECONDS = 0.2
PUSH = (10.0, 18.0)  # metres per second squared


@dataclass(frozen=True)
class Part:
    """The simulated solid of one object, in its frame."""

    object: object
    center: np.ndarray
    shape: str
    size: np.ndarray  # full extents
    hull: np.ndarray | None
    body: object
    kinematic: bool


@dataclass(frozen=True)
class Tick:
    contacts: int
    depth: float
    kinetic: float
    potential: float
    step_ns: int


THIN = 1 / 3  # a part thinner than this, compared with its width, meets the air as a wing


def surroundings(settings):
    """The native configuration for the settings of a run."""
    config = native.Config()
    config.dt, config.seed, config.grip = settings.dt, settings.seed, settings.grip
    config.gravity = (0.0, 0.0, settings.gravity)
    if settings.air:
        turn = np.radians(settings.wind_angle)
        config.density, config.viscosity = AIR
        config.wind = (settings.wind * np.cos(turn), settings.wind * np.sin(turn), 0.0)
    return config


def thin(shape, half, hull=None):
    """Whether a solid is flat enough to feel lift."""
    if shape in ("none", "sphere"):
        return False
    size = np.sort(np.ptp(np.asarray(hull), axis=0) if hull is not None and len(hull) else np.asarray(half))
    return bool(size[0] < THIN * size[1])


def _rigid(matrix):
    linear = matrix[:3, :3]
    if np.abs(linear @ linear.T - np.eye(3)).max() > 1e-6 or np.linalg.det(linear) < 0:
        raise EngineError("validation", reason="body_scale")
    out = matrix.copy()
    u, _, vt = np.linalg.svd(linear)
    out[:3, :3] = u @ vt
    return out


class Run:
    """Owner-thread bound, like the native world it wraps."""

    def __init__(self, asset, settings: RunSettings):
        self.asset, self.settings = asset, settings
        info = asset.info
        self.order = [o.id for o in info.objects]
        self.rest = np.array([s.frame for s in asset.index.surfaces]).reshape(-1, 4, 4)
        clip = clip_of(info.rig) if settings.scenario == "rig-motion" else None
        if settings.scenario == "rig-motion" and (clip is None or not clip.tracks):
            raise EngineError("validation", reason="run_clip")
        self.player = Player(info, clip=clip)
        still = Player(info).evaluate(0)[0]
        self.unposed = np.linalg.inv(still) @ self.rest
        self._build(info, clip)
        self.total = settings.ticks
        if self.total * (max(1, len(self.parts)) * 128 + TICK_BYTES) > RECORD_LIMIT:
            raise EngineError("capability", reason="run_length")
        self.frames, self.stats, self.events, self.missed = [], [], [], 0
        self.reset()

    def _build(self, info, clip):
        parents = {o.id: o.parent for o in info.objects}
        moving = {t.object for t in clip.tracks} if clip else set()

        def chain(oid):
            while oid is not None:
                yield oid
                oid = parents[oid]

        parts = []
        for obj in info.objects:
            solid = outline(self.asset, obj)
            if solid is None:
                continue
            kind, center, size, hull = solid
            body = obj.component.body
            if body is not None and not body.dynamic:
                kinematic = bool(moving.intersection(chain(obj.id)))
            else:
                kinematic = body is None and bool(moving.intersection(chain(obj.id)))
            parts.append(Part(obj.id, center, kind, size, hull, body, kinematic))
        dynamic = {p.object for p in parts if p.body and p.body.dynamic}
        if not parts:
            raise EngineError("validation", reason="run_bodies")
        self.carrier = np.full(len(self.order), -1)
        where = {p.object: i for i, p in enumerate(parts)}
        for n, oid in enumerate(self.order):
            above = next((a for a in chain(oid) if a in dynamic), None)
            if above is None:
                continue
            self.carrier[n] = where[above]
            if oid in where and oid not in dynamic:
                raise EngineError("validation", reason="body_nested")
        config = surroundings(self.settings)
        self.substeps = config.substeps
        self.world = native.Runtime(config)
        self.joints = []  # parts with a physical joint
        edits, offsets = [], []
        # With a clip, bodies start where the clip starts.
        start = self.player.evaluate(0)[0] @ self.unposed
        self.start = start
        for part in parts:
            entity = native.Entity()
            entity.instance = entity.object = str(part.object)
            entity.source = str(info.document)
            offset = np.eye(4)
            offset[:3, 3] = part.center
            pose = _rigid(start[self.order.index(part.object)] @ offset)
            entity.position = pose[:3, 3]
            entity.rotation = euler(pose[:3, :3])
            entity.shape = part.shape
            if part.hull is not None:
                entity.hull = [tuple(p) for p in part.hull]
            else:
                entity.size = part.size / 2
            entity.kinematic = part.kinematic
            if part.body:
                entity.friction = part.body.friction
                entity.restitution = part.body.restitution
                if part.body.dynamic:
                    entity.mass = part.body.mass
                    entity.wing = float(self.settings.air and thin(part.shape, part.size, part.hull))
            edits.append(native.Edit(None, entity))
            offsets.append(offset)
        self.handles = self.world.apply(self.world.snapshot().stamp, edits)
        self.names = {h.slot: p.object for h, p in zip(self.handles, parts)}
        self.moves = [p.object in dynamic for p in parts]
        self.parts = tuple(parts)
        self.offsets = np.array(offsets)
        self.unoffset = np.linalg.inv(self.offsets)
        rows = [self.order.index(p.object) for p in parts]
        # A mesh follows its carrier rigidly from the starting arrangement.
        self.follow = np.array(
            [
                self.unoffset[c] @ np.linalg.inv(start[rows[c]]) @ start[n]
                if c >= 0
                else np.eye(4)
                for n, c in enumerate(self.carrier)
            ]
        ).reshape(-1, 4, 4)
        self.rows = rows
        rng = np.random.default_rng(self.settings.seed)
        self.pushes = []
        if self.settings.scenario == "rigid-body":
            for handle, part in zip(self.handles, parts):
                if part.object in dynamic:
                    turn, strength = rng.uniform(0, 2 * np.pi), rng.uniform(*PUSH)
                    force = part.body.mass * strength
                    self.pushes.append(
                        native.Force(handle, (force * np.cos(turn), force * np.sin(turn), 0.0))
                    )

    @property
    def tick(self):
        """Last simulated tick."""
        return max(0, len(self.frames) - 1)

    @property
    def finished(self):
        return self.tick >= self.total

    def _matrices(self, snapshot):
        return snapshot.matrices().reshape(-1, 4, 4)

    def _record(self, snapshot, elapsed):
        """Publish a tick. Readers on other threads see it complete or not at all."""
        frame = self._matrices(snapshot)
        frame.setflags(write=False)
        self.trail.update(frame.tobytes())
        self._touches()
        s = snapshot.stats
        now = Tick(s.contacts, s.depth, s.kinetic, s.potential, elapsed)
        self.stats.append(now)
        self.peak = Tick(*map(max, zip(astuple(now), astuple(self.peak)))) if self.peak else now
        self.busy += elapsed
        for e in snapshot.events:
            if len(self.events) < EVENT_LIMIT:
                self.events.append((e.tick, e.kind, self.names[e.a.slot], self.names[e.b.slot]))
            else:
                self.missed += 1
        self.frames.append(frame)

    def _touches(self):
        """Contact points of this tick: rows of point, normal and force, and the two parts of each."""
        rows, pairs = self.world.contacts()
        self.trail.update(rows.tobytes())
        slots = {h.slot: i for i, h in enumerate(self.handles)}
        self.recorded += len(rows)
        if len(rows):
            self.hardest = max(self.hardest, float(np.linalg.norm(rows[:, 6:], axis=1).max()))
        self.points.append((rows.astype(np.float32), np.array(
            [(slots[a.slot], slots[b.slot]) for a, b in pairs], np.int16).reshape(-1, 2))
            if self.recorded <= POINT_LIMIT else None)

    def touching(self, tick):
        """Contacts of a recorded tick as (point, force on the second part, first part, second part).

        The second part is one that moves. None when the recording holds no points for this tick.
        """
        if self.points[tick] is None:
            return None
        rows, pairs = self.points[tick]
        return [(r[:3], r[6:], int(a), int(b)) if self.moves[b] else (r[:3], -r[6:], int(b), int(a))
                for r, (a, b) in zip(rows, pairs)]

    def pushed(self, tick):
        """Forces that the scenario applied to reach this tick, as (part, force)."""
        if not tick or (tick - 1) * self.settings.dt >= PUSH_SECONDS:
            return []
        slots = {h.slot: i for i, h in enumerate(self.handles)}
        return [(slots[f.body.slot], np.array(f.newtons)) for f in self.pushes]

    def helped(self):
        """Words for each help from outside that this run gives to a model."""
        return ()

    def limits(self):
        return ()

    @cached_property
    def conditions(self):
        """The physics behind this run."""
        winged = self.settings.air and any(p.shape != "none" and m and thin(p.shape, *self._girth(p))
                                           for p, m in zip(self.parts, self.moves))
        return Conditions(**common(self.settings.grip, self.settings.dt, self.substeps), help=self.helped(),
                          wing=1.0 if winged else None, actuators=self.limits())

    @staticmethod
    def _girth(part):
        return part.size, part.hull

    def joint(self, tick, oid):
        """Measured joint values exist only where joints are physical."""
        return None

    def reset(self):
        """Back to tick zero with the same seed, so the same run follows."""
        self.world.stop()
        self.world.start()
        self.frames, self.stats, self.events, self.missed = [], [], [], 0
        self.points, self.recorded, self.hardest = [], 0, 0.0
        self.trail, self.peak, self.busy = sha256(), None, 0
        self.work, self.help_work = 0.0, 0.0  # J of the joint motors and of help from outside, braking counts too
        self._record(self.world.snapshot(), 0)

    def _commands(self, tick):
        """Forces, kinematic motions and joint drives of the next tick."""
        forces = self.pushes if tick * self.settings.dt < PUSH_SECONDS else []
        motions = []
        if self.player.clip:
            time = min((tick + 1) * self.settings.dt, self.player.duration)
            pose = self.player.evaluate(time)[0] @ self.unposed
            motions = [
                native.Motion(h, tuple(_rigid(pose[row] @ offset).flat))
                for h, part, row, offset in zip(self.handles, self.parts, self.rows, self.offsets)
                if part.kinematic
            ]
        return forces, motions, []

    def advance(self, count=1):
        """Simulate up to `count` ticks. Returns how many ran."""
        done = 0
        while done < count and not self.finished:
            tick = self.tick
            commands = self._commands(tick)
            began = perf_counter_ns()
            snapshot = self.world.step(self.world.snapshot().stamp, 1, *commands)
            self._record(snapshot, perf_counter_ns() - began)
            done += 1
        return done

    def time(self, tick):
        return tick * self.settings.dt

    def matrices(self, tick):
        """Draw matrices for every object, in document order, from the recording."""
        pose = (
            self.player.evaluate(min(self.time(tick), self.player.duration))[0] @ self.unposed
            if self.player.clip
            else self.start.copy()
        )
        held = self.carrier >= 0
        pose[held] = self.frames[tick][self.carrier[held]] @ self.follow[held]
        return pose

    def colliders(self, tick):
        """(shape, world matrix, full extents, hull) for each body."""
        return [
            (p.shape, self.frames[tick][i], p.size, p.hull) for i, p in enumerate(self.parts)
        ]

    def digest(self):
        """Equal for equal trajectories, so a repeated run can be compared."""
        return self.trail.copy().hexdigest()

    def close(self):
        self.world.stop()
