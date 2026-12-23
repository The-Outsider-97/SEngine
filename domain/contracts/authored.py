"""Environments that a user defines on a scene of the project. SI units throughout.

A `Definition` is what the user edits. A `Compiled` environment is the frozen pair of a definition
and the solids of one exact scene revision. Its digest is its identity, so a policy, a score or an
experiment can never silently refer to another scene or other rules.
"""

import re
from functools import cached_property
from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, model_serializer, model_validator

from ...utils.engine_helpers import digest, record_bytes
from .asset import Hash, Record
from .environment import AuthoredParameters, task_key

Label = Annotated[str, Field(pattern=r"^[a-z][a-z0-9-]{0,23}$")]
Coordinate = Annotated[float, Field(ge=-1e4, le=1e4)]
Point = tuple[Coordinate, Coordinate, Coordinate]
Length = Annotated[float, Field(ge=0, le=1e3)]
Size = tuple[Length, Length, Length]
Half = Annotated[float, Field(ge=0.001, le=1000)]
Weight = Annotated[float, Field(ge=0, le=5)]
BYTES = 1024**2  # of one compiled environment
SAMPLES = 2400  # of one joint in a clip that plays during an episode


def without(record, handler, *fields):
    """Plain values without fields that are not in use, so what was frozen before they existed keeps its digest."""
    out = handler(record)
    for name in fields:
        if not getattr(record, name):
            out.pop(name, None)
    return out


def label(name, taken=()):
    """A short unique name for observations, actions and results."""
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    base = (base if base[:1].isalpha() else f"part-{base}").strip("-")[:20].rstrip("-")
    out, n = base, 2
    while out in taken:
        out, n = f"{base}-{n}", n + 1
    return out


# ---- What the user defines ----


class Motor(Record):
    """A position servo on a joint. One action moves its command by `step`."""

    joint: UUID
    step: float = Field(gt=0, le=10)  # rad or m for each decision
    effort: float = Field(gt=0, le=1e5)  # largest N m or N
    bandwidth: float = Field(default=12.0, ge=1, le=60)  # rad/s, how fast the joint follows
    lead: float = Field(gt=0, le=20)  # how far the command may run ahead of the joint


class Thruster(Record):
    """A force on a free or jointed body. One action pushes along one axis for one decision."""

    body: UUID
    force: float = Field(gt=0, le=10000)
    axes: tuple[Literal["x", "y", "z"], ...] = Field(default=("x", "y"), min_length=1, max_length=3)

    @model_validator(mode="after")
    def once(self):
        if len(set(self.axes)) != len(self.axes):
            raise ValueError("repeated axis")
        return self


class ReachGoal(Record):
    """Bring a point of an object into the tolerance of a target.

    Targets are drawn in the box `center` ± `half`. With `reachable`, they are drawn as places that
    the motors can bring the point to, and only those inside the box count.
    """

    kind: Literal["reach"] = "reach"
    object: UUID
    point: Point = (0.0, 0.0, 0.0)  # in the frame of the object
    center: Point
    half: Size
    reachable: bool = False
    clear: float = Field(default=0.0, ge=0, le=100)  # smallest distance from the start to a target


class JointGoal(Record):
    """Bring a joint to a target value drawn from a range."""

    kind: Literal["joint"] = "joint"
    joint: UUID
    lower: float = Field(ge=-1000, le=1000)
    upper: float = Field(ge=-1000, le=1000)

    @model_validator(mode="after")
    def order(self):
        if self.lower > self.upper:
            raise ValueError("goal range")
        return self


class SurviveGoal(Record):
    """Reach the horizon without breaking a rule."""

    kind: Literal["survive"] = "survive"


class EventsGoal(Record):
    """Make the events happen that end the episode as won."""

    kind: Literal["events"] = "events"


Goal = Annotated[ReachGoal | JointGoal | SurviveGoal | EventsGoal, Field(discriminator="kind")]


class Contacts(Record):
    """The episode fails when one of these objects touches something new."""

    kind: Literal["contact"] = "contact"
    objects: tuple[UUID, ...] = Field(min_length=1, max_length=64)


class Range(Record):
    """The episode fails when a joint leaves this range."""

    kind: Literal["range"] = "range"
    joint: UUID
    lower: float = Field(ge=-1000, le=1000)
    upper: float = Field(ge=-1000, le=1000)

    @model_validator(mode="after")
    def order(self):
        if self.lower >= self.upper:
            raise ValueError("rule range")
        return self


class Zone(Record):
    """The episode fails when the origin of an object leaves this box."""

    kind: Literal["zone"] = "zone"
    object: UUID
    center: Point
    half: Size


Rule = Annotated[Contacts | Range | Zone, Field(discriminator="kind")]


class Touch(Record):
    """An object makes contact with another one."""

    kind: Literal["touch"] = "touch"
    object: UUID
    other: UUID


class Timer(Record):
    """So many seconds of the episode have passed."""

    kind: Literal["time"] = "time"
    seconds: float = Field(ge=0, le=400)


class Event(Record):
    """Something that is noticed once, then paid for, and that can end the episode.

    A zone notices an object whose origin comes into its box, a range a joint that comes between its
    values. With `after`, an earlier event in the list has to happen first, so events form stages.
    """

    name: str = Field(min_length=1, max_length=40)
    when: Annotated[Zone | Range | Touch | Timer, Field(discriminator="kind")]
    after: int | None = Field(default=None, ge=0, le=7)
    reward: Weight = 1.0
    ends: Literal["", "won", "lost"] = ""


class Start(Record):
    """Random start of an episode. Zero everywhere means that only the target changes."""

    joints: float = Field(default=0.0, ge=0, le=1)  # part of the way to the limits, for every joint
    offset: Size = (0.0, 0.0, 0.0)  # largest shift of every free body in metres


class Rewards(Record):
    """Weights of the reward terms. They are positive, the engine gives them their sign."""

    progress: Weight = 2.0  # for each metre or radian closer to the target
    success: Weight = 1.0
    failure: Weight = 1.0
    time: Weight = 0.01  # cost of a decision, or the pay for one when the goal is to survive
    effort: Weight = 0.002


class Definition(Record):
    """An environment as the user edits it. Objects are named by their identity in the scene."""

    format: Literal[1] = 1
    id: UUID
    name: str = Field(min_length=1, max_length=80)
    document: UUID
    motors: tuple[Motor, ...] = Field(default=(), max_length=12)
    thrusters: tuple[Thruster, ...] = Field(default=(), max_length=4)
    goal: Goal
    rules: tuple[Rule, ...] = Field(default=(), max_length=16)
    events: tuple[Event, ...] = Field(default=(), max_length=8)
    watch: tuple[UUID, ...] = Field(default=(), max_length=8)  # further joints to observe
    clearance: bool = False  # observe the free height below the reaching point
    clip: UUID | None = None  # joints without a motor follow this clip over and over, instead of swinging freely
    start: Start = Start()
    rewards: Rewards = Rewards()
    density: float = Field(default=1000.0, gt=0, le=25000)  # kg/m³ of moving solids without a mass
    damping: float = Field(default=0.0, ge=0, le=1e5)  # of every joint, N m s/rad or N s/m
    tolerance: float = Field(default=0.05, ge=0.001, le=10)
    dwell: int = Field(default=3, ge=1, le=50)  # decisions in a row inside the tolerance
    horizon: int = Field(default=80, ge=5, le=200)
    gravity: float = Field(default=9.81, ge=0, le=30)
    rate: Literal[30, 60, 120, 240] = 60  # native ticks per second
    decision_ticks: int = Field(default=6, ge=1, le=60)

    @model_validator(mode="after")
    def consistent(self):
        if not self.motors and not self.thrusters:
            raise ValueError("an environment needs a motor or a thruster")
        for items in ([m.joint for m in self.motors], [t.body for t in self.thrusters], self.watch):
            if len(set(items)) != len(items):
                raise ValueError("repeated object")
        if self.actions > 32:
            raise ValueError("too many actions")
        if self.goal.kind == "survive" and not self.rules:
            raise ValueError("a survival goal needs a rule that can be broken")
        if any(e.after is not None and e.after >= i for i, e in enumerate(self.events)):
            raise ValueError("an event can only wait for an earlier one")
        if self.goal.kind == "events" and not any(e.ends == "won" for e in self.events):
            raise ValueError("this goal needs an event that wins")
        if self.goal.kind == "reach" and self.goal.reachable and not self.motors:
            raise ValueError("reachable targets need motors")
        return self

    @model_serializer(mode="wrap")
    def plain(self, handler):
        return without(self, handler, "clip")

    @property
    def actions(self):
        return 1 + 2 * len(self.motors) + 2 * sum(len(t.axes) for t in self.thrusters)


# ---- What the scene supplies ----


class Part(Record):
    """One native body. Lengths and frames are rigid and relative to the parent part."""

    name: Label
    object: UUID
    kind: Literal["static", "free", "hinge", "slide", "weld"]
    parent: int | None = Field(default=None, ge=0, le=511)
    position: Point
    rotation: tuple[float, float, float]  # intrinsic xyz in radians
    shape: Literal["none", "box", "sphere", "convex"] = "none"
    half: tuple[Half, Half, Half] = (0.1, 0.1, 0.1)
    hull: tuple[Point, ...] = Field(default=(), max_length=256)
    mass: float = Field(default=0.0, ge=0, le=1e5)
    friction: float = Field(default=0.8, ge=0, le=10)
    restitution: float = Field(default=0.0, ge=0, le=1)
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    lower: float = Field(default=0.0, ge=-1000, le=1000)
    upper: float = Field(default=0.0, ge=-1000, le=1000)
    value: float = Field(default=0.0, ge=-1000, le=1000)
    apart: tuple[int, ...] = Field(default=(), max_length=511)  # parts that it never collides with

    @property
    def joint(self):
        return self.kind in ("hinge", "slide")

    @model_validator(mode="after")
    def solid(self):
        solid = self.shape != "none"
        if (self.kind in ("hinge", "slide")) != (self.lower < self.upper) or not (
                self.lower <= self.value <= self.upper):
            raise ValueError("joint range")
        if not solid and not self.joint or (self.shape == "convex") != bool(self.hull):
            raise ValueError("part shape")
        if (self.mass > 0) != (solid and self.kind != "static") or self.kind == "weld" and self.parent is None:
            raise ValueError("part mass")
        if self.kind in ("static", "free") and self.parent is not None:
            raise ValueError("part parent")
        return self


class Mount(Record):
    """Where an object of the document hangs. The frame is relative to its part, or to the world."""

    object: UUID
    name: str = Field(min_length=1, max_length=80)
    part: int | None = Field(default=None, ge=0, le=511)
    parent: int | None = Field(default=None, ge=0, le=255)  # row of the parent object
    position: Point
    rotation: tuple[float, float, float]


class SceneModel(Record):
    """The solids and joints of one scene revision, ready for the native engine."""

    document: UUID
    revision: int = Field(ge=1)
    sha256: Hash
    parts: tuple[Part, ...] = Field(min_length=1, max_length=512)
    mounts: tuple[Mount, ...] = Field(min_length=1, max_length=256)
    notes: tuple[Annotated[str, Field(max_length=200)], ...] = Field(default=(), max_length=64)

    @model_validator(mode="after")
    def ordered(self):
        if len({p.name for p in self.parts}) != len(self.parts):
            raise ValueError("duplicate part")
        for i, part in enumerate(self.parts):
            if part.parent is not None and (part.parent >= i or self.parts[part.parent].kind == "static"):
                raise ValueError("part order")
            if any(k <= i or k >= len(self.parts) for k in part.apart):
                raise ValueError("part exclusion")
        rows, objects = len(self.mounts), {m.object for m in self.mounts}
        if len(objects) != rows or not {p.object for p in self.parts} <= objects:
            raise ValueError("mounts")
        for m in self.mounts:
            if m.part is not None and m.part >= len(self.parts) or m.parent is not None and m.parent >= rows:
                raise ValueError("mount reference")
        return self

    def mount(self, oid):
        return next((m for m in self.mounts if m.object == oid), None)

    def joint(self, oid):
        """Index of the part that a joint moves, or None."""
        return next((i for i, p in enumerate(self.parts) if p.object == oid and p.joint), None)

    def solids(self, oid):
        """Indices of the solid parts of an object and everything below it."""
        inside = set()
        for row, mount in enumerate(self.mounts):
            seen, at = 0, row
            while at is not None and seen <= len(self.mounts):
                if self.mounts[at].object == oid:
                    inside.add(mount.object)
                    break
                at, seen = self.mounts[at].parent, seen + 1
        return tuple(i for i, p in enumerate(self.parts) if p.object in inside and p.shape != "none")

    def pushed(self, oid):
        """Index of the solid that a force on this object acts on, or None."""
        return next((i for i in self.solids(oid) if self.parts[i].mass), None)


class Follow(Record):
    """What a clip asks of one joint, for each native tick. It starts again after the last value."""

    part: int = Field(ge=0, le=511)
    values: tuple[float, ...] = Field(min_length=1, max_length=SAMPLES)


class Compiled(Record):
    """A definition frozen together with its scene. `key` is what every result refers to."""

    format: Literal[1] = 1
    definition: Definition
    scene: SceneModel
    follow: tuple[Follow, ...] = Field(default=(), max_length=512)

    @model_serializer(mode="wrap")
    def plain(self, handler):
        return without(self, handler, "follow")

    @model_validator(mode="after")
    def resolved(self):
        d, scene = self.definition, self.scene
        if d.document != scene.document:
            raise ValueError("another document")
        goal = d.goal
        joints = [m.joint for m in d.motors] + list(d.watch) + [r.joint for r in d.rules if r.kind == "range"]
        joints += [e.when.joint for e in d.events if e.when.kind == "range"]
        if goal.kind == "joint":
            joints.append(goal.joint)
        if any(scene.joint(o) is None for o in joints):
            raise ValueError("unknown joint")
        if goal.kind == "joint":
            part = scene.parts[scene.joint(goal.joint)]
            if not part.lower <= goal.lower <= goal.upper <= part.upper:
                raise ValueError("goal outside the joint limits")
        touching = [o for e in d.events if e.when.kind == "touch" for o in (e.when.object, e.when.other)]
        placed = [r.object for r in d.rules if r.kind == "zone"]
        placed += [e.when.object for e in d.events if e.when.kind in ("zone", "touch")]
        placed += ([goal.object] if goal.kind == "reach" else [])
        if any(scene.mount(o) is None or scene.mount(o).part is None for o in placed):
            raise ValueError("the object does not move")
        if any(not scene.solids(o) for o in touching) or any(
                not scene.solids(o) for r in d.rules if r.kind == "contact" for o in r.objects):
            raise ValueError("the object has no solid")
        if any(scene.pushed(t.body) is None for t in d.thrusters):
            raise ValueError("a thruster needs a moving solid")
        driven = {scene.joint(m.joint) for m in d.motors}
        rest = [i for i, p in enumerate(scene.parts) if p.joint and i not in driven] if d.clip else []
        if [f.part for f in self.follow] != rest:
            raise ValueError("a clip moves every joint without a motor")
        for f in self.follow:
            if not all(scene.parts[f.part].lower <= v <= scene.parts[f.part].upper for v in f.values):
                raise ValueError("clip outside the joint limits")
        return self

    @cached_property
    def data(self):
        return record_bytes(self, BYTES)

    @cached_property
    def key(self):
        return digest(self.data)

    @property
    def task(self):
        """The short name under which this environment appears next to the built-in tasks."""
        return task_key(self.parameters())

    def parameters(self, **changes):
        """The settings of the definition as tunable parameters."""
        d = self.definition
        return AuthoredParameters(**{**dict(environment=self.key, horizon=d.horizon, tolerance=d.tolerance,
                                            gravity=d.gravity), **changes})
