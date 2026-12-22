"""One recorded physics run of a compiled document. It never writes to the document."""

from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter_ns

import numpy as np

from .. import _native as native
from ..domain.contracts.asset import Collider
from ..domain.contracts.simulation import RunSettings
from ..geometry.tessellation import euler
from ..rigging.animation import Player, clip_of
from ..utils.engine_errors import EngineError

RECORD_LIMIT = 256 << 20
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


def outline(asset, obj):
    """The collider an object will use, or None. Raises when it cannot be built."""
    component = obj.component
    if component is None or component.body is None and component.collider is None:
        return None
    collider = component.collider or Collider(type="box")
    if collider.type == "none":
        if component.body is not None:
            raise EngineError("validation", reason="body_shape")
        return None
    points = asset.buffers[obj.id][0] if obj.id in asset.buffers else None
    if points is None and (collider.size is None or collider.type == "convex"):
        raise EngineError("validation", reason="body_mesh")
    lo, hi = (points.min(0), points.max(0)) if points is not None else (np.zeros(3),) * 2
    center = np.array(collider.center) if collider.center else (lo + hi) / 2
    size = np.array(collider.size) if collider.size else np.maximum(hi - lo, 0.002)
    if collider.type == "sphere":
        size = np.full(3, size.max())
    hull = None
    if collider.type == "convex":
        hull = _hull(points)
        center = np.zeros(3)
    return collider.type, center, size, hull


def _hull(points):
    """Extreme points in evenly spread directions. Exact when the mesh is small."""
    points = np.unique(points, axis=0)
    if len(points) <= 256:
        return points
    n = np.arange(240) + 0.5
    polar, turn = np.arccos(1 - 2 * n / 240), np.pi * (1 + 5**0.5) * n
    rays = np.stack(
        (np.cos(turn) * np.sin(polar), np.sin(turn) * np.sin(polar), np.cos(polar)), 1
    )
    rays = np.concatenate((rays, np.eye(3), -np.eye(3)))
    return points[np.unique((points @ rays.T).argmax(0))]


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
        if self.total * max(1, len(self.parts)) * 128 > RECORD_LIMIT:
            raise EngineError("capability", reason="run_length")
        self.frames, self.stats, self.events = [], [], []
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
        config = native.Config()
        config.dt, config.seed = self.settings.dt, self.settings.seed
        config.gravity = (0.0, 0.0, self.settings.gravity)
        self.world = native.Runtime(config)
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
            edits.append(native.Edit(None, entity))
            offsets.append(offset)
        self.handles = self.world.apply(self.world.snapshot().stamp, edits)
        self.names = {h.slot: p.object for h, p in zip(self.handles, parts)}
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
        return len(self.frames) - 1

    @property
    def finished(self):
        return self.tick >= self.total

    def _record(self, snapshot, elapsed):
        self.frames.append(snapshot.matrices().reshape(-1, 4, 4))
        s = snapshot.stats
        self.stats.append(Tick(s.contacts, s.depth, s.kinetic, s.potential, elapsed))
        for e in snapshot.events:
            self.events.append((e.tick, e.kind, self.names[e.a.slot], self.names[e.b.slot]))

    def reset(self):
        """Back to tick zero with the same seed, so the same run follows."""
        self.world.stop()
        self.world.start()
        self.frames.clear()
        self.stats.clear()
        self.events.clear()
        self._record(self.world.snapshot(), 0)

    def advance(self, count=1):
        """Simulate up to `count` ticks. Returns how many ran."""
        done = 0
        while done < count and not self.finished:
            tick = self.tick
            forces = self.pushes if tick * self.settings.dt < PUSH_SECONDS else []
            motions = []
            if self.player.clip:
                time = min((tick + 1) * self.settings.dt, self.player.duration)
                pose = self.player.evaluate(time)[0] @ self.unposed
                motions = [
                    native.Motion(h, tuple(_rigid(pose[row] @ offset).flat))
                    for h, part, row, offset in zip(
                        self.handles, self.parts, self.rows, self.offsets
                    )
                    if part.kinematic
                ]
            began = perf_counter_ns()
            snapshot = self.world.step(self.world.snapshot().stamp, 1, forces, motions)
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
        return sha256(np.array(self.frames).tobytes()).hexdigest()

    def close(self):
        self.world.stop()
