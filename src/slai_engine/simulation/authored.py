"""Tasks made from a user-defined environment: a scene, motors or thrusters, a goal and rules.

Observations, actions and rewards follow from the definition alone. Numbers that decide anything
are computed one by one, so an episode repeats bit for bit on the same build.
"""

import math
import threading
from collections import deque
from typing import NamedTuple
from weakref import WeakValueDictionary

import numpy as np

from .. import _native as native
from .._native import Drive, Edit, Force
from ..domain.contracts.authored import Compiled, label
from ..domain.contracts.environment import Action, AuthoredParameters, Environment, Term
from ..utils.engine_errors import EngineError
from .scene import build, carried
from .tasks import ENGINE, Task

TRIES = 400  # draws of one target
POSES = 48  # poses that the reference controller compares when one joint at a time is not enough
AXES = {"x": 0, "y": 1, "z": 2}
RAY = 1.0
BANDWIDTH = 25.0  # rad/s of the servos that follow a clip, as in a run with physical joints
EFFORT = 1e4  # N m or N of the same servos
GEAR = 0.3  # inertia of the drive of a loaded joint, as a part of what it carries
AHEAD = 10  # decisions that the reference controller looks ahead when it chooses a move
TRIAL = 2.0  # seconds that it tries each move
TURNING = 0.02  # rad in one decision, from which a move counts as a turn


def rows(m):
    """A 4 by 4 matrix as nested tuples, from 16 numbers."""
    return tuple(tuple(m[4 * i : 4 * i + 4]) for i in range(4))


def times(a, b):
    return tuple(tuple(a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j] + a[i][3] * b[3][j]
                       for j in range(4)) for i in range(4))


def place(m, p):
    return tuple(m[i][0] * p[0] + m[i][1] * p[1] + m[i][2] * p[2] + m[i][3] for i in range(3))


def aim(m, v):
    return tuple(m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2] for i in range(3))


def cross(a, b):
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


def wrapped(angle):
    """The same angle between minus and plus half a turn."""
    return math.atan2(math.sin(angle), math.cos(angle))


def rigid(position, rotation):
    """Frame of a position and intrinsic xyz angles, as the native engine reads them."""
    out = ((1.0, 0, 0, 0), (0, 1.0, 0, 0), (0, 0, 1.0, 0), (0, 0, 0, 1.0))
    for k, angle in enumerate(rotation):
        c, s = math.cos(angle), math.sin(angle)
        i, j = (k + 1) % 3, (k + 2) % 3
        t = [[float(a == b) for b in range(4)] for a in range(4)]
        t[i][i] = t[j][j] = c
        t[i][j], t[j][i] = -s, s
        out = times(out, t)
    return tuple((*row[:3], p) for row, p in zip(out[:3], position)) + (out[3],)


def moved(part, value):
    """The motion of a joint at `value`, in its own frame."""
    x, y, z = part.axis
    if part.kind == "slide":
        return (1.0, 0, 0, x * value), (0, 1.0, 0, y * value), (0, 0, 1.0, z * value), (0, 0, 0, 1.0)
    c, s = math.cos(value), math.sin(value)
    k = 1 - c
    return ((c + x * x * k, x * y * k - z * s, x * z * k + y * s, 0),
            (y * x * k + z * s, c + y * y * k, y * z * k - x * s, 0),
            (z * x * k - y * s, z * y * k + x * s, c + z * z * k, 0), (0, 0, 0, 1.0))


def back(m, v):
    """A world vector in the axes of a frame."""
    return tuple(m[0][i] * v[0] + m[1][i] * v[1] + m[2][i] * v[2] for i in range(3))


class Aim(NamedTuple):
    """What the goal asks for at this moment: a point of a part at a place, or a joint at a value."""

    kind: str  # point or joint
    part: int
    point: tuple  # in the frame of the part
    target: object


class Plan:
    """Everything about a compiled environment that does not change between episodes."""

    def __init__(self, compiled: Compiled):
        self.compiled, self.scene = compiled, compiled.scene
        d = self.definition = compiled.definition
        parts = self.scene.parts
        self.locals = [rigid(p.position, p.rotation) for p in parts]
        self.motors = [(self.scene.joint(m.joint), m) for m in d.motors]
        self.thrusters = [(self.scene.pushed(t.body), t) for t in d.thrusters]
        self.dt = d.decision_ticks / d.rate
        sensed = [i for i, _ in self.motors]
        for oid in (*d.watch, *(r.joint for r in d.rules if r.kind == "range"),
                    *(e.when.joint for e in d.events if e.when.kind == "range"),
                    *((d.goal.joint,) if d.goal.kind == "joint" else ())):
            if self.scene.joint(oid) not in sensed:
                sensed.append(self.scene.joint(oid))
        self.sensed = sensed
        self.ranges = [(self.scene.joint(r.joint), r) for r in d.rules if r.kind == "range"]
        self.zones = [(self.mounted(r.object), r) for r in d.rules if r.kind == "zone"]
        self.tilts = [(self.scene.mount(r.object).part, r) for r in d.rules if r.kind == "tilt"]
        self.moves = [(m, {f.part: f.values for f in values}) for m, values in zip(d.moves, compiled.moves)]
        self.clips = list(dict.fromkeys(m.clip for m in d.moves))  # moves with the same clip share how far it is
        self.beats = [next(max(len(v) for v in values.values()) for m, values in self.moves if m.clip == c) for c in self.clips]
        self.balances = [(self.scene.pushed(b.body), b) for b in d.balance]
        self.spinning = bool(d.balance) or any(x.kind == "spin" for x in d.senses)
        self.moving = bool(d.thrusters) or any(x.kind == "velocity" for x in d.senses)
        self.fragile = {i for r in d.rules if r.kind == "contact" for o in r.objects for i in self.scene.solids(o)}
        self.goal = d.goal
        self.tip = None
        if d.goal.kind == "reach":
            part, frame = self.mounted(d.goal.object)
            self.tip = part, place(frame, d.goal.point)
        self.events = [self.noticed(e) for e in d.events]
        # Which kinds of aim can occur decides what the policy has to sense.
        aims = {"reach": {"point"}, "joint": {"joint"}, "survive": set()}.get(d.goal.kind)
        self.aims = aims if aims is not None else {
            {"zone": "point", "touch": "point", "range": "joint"}.get(e.when.kind) for e in d.events if e.ends != "lost"} - {None}
        self.lines = {i: set(self.line(i)) for i in range(len(parts))}
        # What a sense of touch belongs to: its own solids, and those of the same mechanism, which do not count.
        self.touch = {x.object: (set(self.scene.solids(x.object)), {
            i for i in range(len(parts)) if parts[i].mass and min(self.lines[i]) == min(self.lines[self.scene.solids(x.object)[0]])})
            for x in d.senses if x.kind == "contact"}
        self.extra = self.fitted()
        self.free = [i for i, p in enumerate(parts) if p.kind == "free"]
        self.joints = [i for i, p in enumerate(parts) if p.joint]
        # What is worth full scale: the size of the place where targets are.
        self.reach = max(0.25, *(2 * h for h in d.goal.half)) / 2 if d.goal.kind == "reach" else self.spread()
        self.environment = self.describe()

    def fitted(self):
        """Springs, wings and strong drives, as values of the native bodies."""
        d, parts, out = self.definition, self.scene.parts, {}
        for p in d.passive:
            i = self.scene.joint(p.joint)
            out[i] = dict(stiffness=p.stiffness, rest=parts[i].value, damping=min(1e6, d.damping + p.damping))
        self.loads = {self.scene.joint(o): carried(parts, self.scene.joint(o)) for o in d.loaded}
        for i, load in self.loads.items():
            out.setdefault(i, {})["armature"] = min(1e5, GEAR * load)
        for oid in d.air.wings if d.air else ():
            for i in self.scene.solids(oid):
                out.setdefault(i, {})["wing"] = d.air.gain
        return out

    def mounted(self, oid):
        mount = self.scene.mount(oid)
        return mount.part, rigid(mount.position, mount.rotation)

    def noticed(self, event):
        """An event with its objects resolved to parts and points."""
        when = event.when
        if when.kind == "range":
            return event, self.scene.joint(when.joint), None
        if when.kind == "time":
            return event, None, None
        part, frame = self.mounted(when.object)
        point = frame[0][3], frame[1][3], frame[2][3]
        if when.kind == "zone":
            return event, part, point
        mount = self.scene.mount(when.other)
        local = rigid(mount.position, mount.rotation)
        return event, part, (point, mount.part, (local[0][3], local[1][3], local[2][3]),
                             set(self.scene.solids(when.object)), set(self.scene.solids(when.other)))

    def spread(self):
        centers = [e.when.center for e in self.definition.events if e.when.kind == "zone"]
        return max([0.25, *(math.dist(a, b) / 2 for a in centers for b in centers)]) if centers else 1.0

    def line(self, part):
        while part is not None:
            yield part
            part = self.scene.parts[part].parent

    def describe(self):
        d, parts = self.definition, self.scene.parts
        terms, actions = [], [Action(name="hold", label="Hold")]
        steps = {i: m for i, m in self.motors}
        rules = {i: r for i, r in self.ranges}
        for i in self.sensed:
            p, turns = parts[i], parts[i].kind == "hinge"
            span = max(abs(p.lower), abs(p.upper), 1e-3)
            if i in rules:  # full scale is where the rule breaks, the values beyond never matter
                span = max(abs(rules[i].lower), abs(rules[i].upper), 1e-3)
            step = steps[i].step / self.dt if i in steps else 1.25 * span
            terms.append(Term(name=f"{p.name}.angle", unit="rad" if turns else "m", scale=min(span, 2.0)))
            terms.append(Term(name=f"{p.name}.rate", unit="rad/s" if turns else "m/s", scale=max(step, 1e-3) * 2))
            if i in steps:
                terms.append(Term(name=f"{p.name}.lead", unit="rad" if turns else "m", scale=steps[i].lead))
        for i, m in self.motors:
            for way, sign in (("up", "+"), ("down", "-")):
                actions.append(Action(name=f"{parts[i].name}.{way}", label=f"{self.title(m.joint)} {sign}"))
        for i, t in self.thrusters:
            named = "own-" if t.own else ""
            for axis in t.axes:
                terms.append(Term(name=f"{parts[i].name}.{named}v{axis}", unit="m/s", scale=1.0))
                if "point" not in self.aims:
                    terms.append(Term(name=f"{parts[i].name}.{axis}", unit="m", scale=1.0))
                for way, sign in (("up", "+"), ("down", "-")):
                    actions.append(Action(name=f"{parts[i].name}.{axis}-{way}",
                                          label=f"Push {self.title(t.body)} {axis.upper()}{sign}"))
            for axis in t.turns:
                for way, sign in (("up", "+"), ("down", "-")):
                    actions.append(Action(name=f"{parts[i].name}.turn-{axis}-{way}",
                                          label=f"Turn {self.title(t.body)} {axis.upper()}{sign}"))
        taken = set()
        for m in d.moves:
            name = label(m.name, taken)
            taken.add(name)
            actions.append(Action(name=f"move.{name}", label=m.name))
        for k in range(len(self.clips)):
            terms += [Term(name=f"move-{k + 1}.{f}", unit="1", scale=1.0) for f in ("sin", "cos", "on")]
        for x in d.senses:
            name = label(self.scene.mount(x.object).name)
            unit, scale, axes = {"tilt": ("rad", 0.5, "xy"), "spin": ("rad/s", 4.0, "xyz"), "velocity": ("m/s", 1.0, "xyz"),
                                 "contact": ("1", 1.0, ("touch",)), "bearing": ("1", 1.0, "xy")}[x.kind]
            terms += [Term(name=f"{name}.{x.kind}" + (f"-{a}" if x.kind != "contact" else ""), unit=unit, scale=scale)
                      for a in axes]
        if "point" in self.aims:
            terms += [Term(name=f"target.d{a}", unit="m", scale=self.reach) for a in "xyz"]
            terms.append(Term(name="target.distance", unit="m", scale=self.reach))
            for i, m in self.motors:
                turns = parts[i].kind == "hinge"
                terms.append(Term(name=f"{parts[i].name}.approach", unit="m", scale=max(1e-3, m.step * (
                    2 * self.reach if turns else 1.0))))
            if d.clearance and d.goal.kind == "reach":
                terms.append(Term(name="clearance.down", unit="m", scale=RAY))
        if "joint" in self.aims:
            aimed = [self.scene.joint(d.goal.joint)] if d.goal.kind == "joint" else [
                part for e, part, _ in self.events if e.when.kind == "range" and e.ends != "lost"]
            wide = max(parts[i].upper - parts[i].lower for i in aimed)
            terms.append(Term(name="target.error", unit="rad" if parts[aimed[0]].kind == "hinge" else "m",
                              scale=max(1e-3, min(1.0, wide / 4))))
        terms += [Term(name=f"event.{i + 1}", unit="1", scale=1.0) for i in range(len(self.events))]
        if len(terms) > 64:
            raise EngineError("validation", reason="environment_rules")
        wins = {"reach": "reached", "joint": "reached", "survive": "survived", "events": "won"}[d.goal.kind]
        if len({t.name for t in terms}) != len(terms):
            raise EngineError("validation", reason="environment_names")
        kinds = {"contact": "collision", "range": "out-of-range", "zone": "left-zone", "tilt": "fallen"}
        losses = dict.fromkeys(kinds[r.kind] for r in d.rules)
        return Environment(
            id=self.compiled.task, version=1, engine=ENGINE, timestep=1 / d.rate, substeps=4,
            decision_ticks=d.decision_ticks, observation=tuple(terms), actions=tuple(actions),
            reward=("progress", "success", "failure", "time", "effort", *(("events",) if d.events else ())),
            outcomes=tuple(dict.fromkeys((wins, *losses, *(e.ends for e in d.events if e.ends), "timeout"))), origin=self.compiled.key,
            limits="Rigid solids with the box, sphere or convex colliders of the scene. Ideal joints with the given "
                   "damping. Motors are position servos with an effort limit and cancel gravity on their own joint."
                   + self.assumed())

    def assumed(self):
        """What a reader has to know about the further physics of this environment."""
        d = self.definition
        return "".join((
            " A balance torque or lift acts on the body from outside." if d.balance else "",
            " Air acts on every moving solid, on wings as on thin plates." if d.air else "",
            f" The force on wings is {d.air.gain:g} times that of the given air." if d.air and d.air.gain != 1 else ""))

    def title(self, oid):
        return self.scene.mount(oid).name[:40]


class Authored(Task):
    """One user-defined environment. `task_class` makes a subclass that knows its plan."""

    parameters = AuthoredParameters
    plan: Plan
    wins = ("reached", "survived", "won")

    def __init__(self, parameters):
        if parameters.environment != self.plan.compiled.key:
            raise ValueError("parameters of another environment")
        super().__init__(parameters)

    def build(self):
        d, s = self.plan.definition, self.settings
        parts = self.plan.scene.parts
        config = native.Config()
        config.dt, config.substeps = self.environment.timestep, self.environment.substeps
        config.gravity = (0, 0, -s.gravity)
        config.grip = d.grip
        if d.air:
            config.density, config.viscosity, config.wind = d.air.density, d.air.viscosity, d.air.wind
        world, self.handles, self.entities = build(parts, config=config, mass=s.mass, friction=s.friction,
                                                   damping=d.damping, extra=self.plan.extra)
        world.start()
        snap = world.snapshot()
        self.slots = {h.slot: i for i, h in enumerate(self.handles)}
        order = [self.slots[h.slot] for h in snap.ids()]
        self.row = {part: row for row, part in enumerate(order)}
        table = snap.joints().tolist()
        poses = snap.matrices().tolist()
        self.rest = {i: rows(poses[self.row[i]]) for i in range(len(parts))}
        # The rotation of each part at the start, inverted.
        self.unturned = {i: (*((m[0][k], m[1][k], m[2][k], 0.0) for k in range(3)), (0.0, 0.0, 0.0, 1.0))
                         for i, m in self.rest.items()}
        self.gains = []
        for i, m in self.plan.motors:
            self.gains.append((*self.servo(i, table[self.row[i]][3], m.bandwidth), m.effort * s.strength))
        idle = {f.part: f.values for f in self.plan.compiled.follow}
        for _, values in self.plan.moves:
            for i in values:
                idle.setdefault(i, (parts[i].value,))
        # Joints that follow a clip: what they do without a move, and their gains.
        self.others = [(i, idle[i], *self.servo(i, table[self.row[i]][3], BANDWIDTH)) for i in sorted(idle)]
        self.held = [(i, b, *self.weigh(i)) for i, b in self.plan.balances]
        self.fade, self.phase, self.active = [0.0] * len(self.plan.moves), [0.0] * len(self.plan.clips), None
        # What rests on something when the scene starts may keep touching it.
        hold = [Drive(self.handles[i], parts[i].value, k, c, limit)
                for (i, _), (k, c, limit) in zip(self.plan.motors, self.gains)] + self.clip(0)
        begun = world.step(snap.stamp, 2, (), (), hold)
        self.resting = {self.pair(e) for e in (*snap.events, *begun.events) if e.kind == "contact.enter"}
        world.stop()
        return world

    def servo(self, joint, inertia, bandwidth):
        """Stiffness and damping of a position servo. One that carries the body is as strong as that needs."""
        load = self.plan.loads.get(joint)
        if load is None:
            return min(1e6, inertia * bandwidth**2), min(1e6, 2 * inertia * bandwidth)
        load = max(load * self.settings.mass, inertia)
        room = inertia * self.environment.substeps / self.environment.timestep  # more damping would shake the joint
        return min(1e6, load * bandwidth**2), min(1e6, 2 * load * bandwidth, room)

    def weigh(self, body):
        """Mass of a mechanism and its inertia about its body, for the balance torque."""
        parts, at = self.plan.scene.parts, [self.rest[body][k][3] for k in range(3)]
        mass = turning = 0.0
        for i, p in enumerate(parts):
            if p.mass and body in self.plan.lines[i]:
                own = p.mass * self.settings.mass
                away = math.dist(at, [self.rest[i][k][3] for k in range(3)])
                size = max((math.hypot(*q) for q in p.hull), default=max(p.half))
                mass, turning = mass + own, turning + own * (away**2 + 0.4 * size**2)
        return mass, turning

    def pair(self, event):
        return tuple(sorted((self.slots[event.a.slot], self.slots[event.b.slot])))

    # ---- Start ----

    def prepare(self, rng):
        """Draw the start and the target. The edited bodies become part of the world of this episode."""
        plan, start, spread = self.plan, self.plan.definition.start, self.settings.spread
        parts, edits = plan.scene.parts, []
        values = {i: parts[i].value for i in plan.joints}
        if start.joints and spread:
            for i in plan.joints:
                p, way = parts[i], float(rng.uniform(-1, 1)) * min(1.0, start.joints * spread)
                values[i] += way * (p.upper - p.value if way > 0 else p.value - p.lower)
        if any(start.offset) and spread:
            for i in plan.free:
                shift = [float(rng.uniform(-1, 1)) * o * spread for o in start.offset]
                self.entities[i].position = tuple(a + b for a, b in zip(parts[i].position, shift))
                edits.append(Edit(self.handles[i], self.entities[i]))
        for i in plan.joints:
            if start.joints:
                self.entities[i].angle = values[i]
                edits.append(Edit(self.handles[i], self.entities[i]))
        if edits:
            self.world.apply(self.world.snapshot().stamp, edits)
        self.first = values
        goal = plan.goal
        if goal.kind == "joint":
            self.target = float(rng.uniform(goal.lower, goal.upper))
        elif goal.kind == "reach":
            self.target = self.draw(rng, goal, values)
        else:
            self.target = None

    def draw(self, rng, goal, values):
        begin = self.forward(values)
        low = [c - h for c, h in zip(goal.center, goal.half)]
        high = [c + h for c, h in zip(goal.center, goal.half)]
        for _ in range(TRIES):
            if goal.reachable:
                trial = dict(values)
                for i, _ in self.plan.motors:
                    p = self.plan.scene.parts[i]
                    trial[i] = float(rng.uniform(p.lower, p.upper))
                point = self.forward(trial)
                if any(not a - 1e-9 <= v <= b + 1e-9 for a, v, b in zip(low, point, high)):
                    continue
            else:
                point = tuple(float(rng.uniform(a, b)) for a, b in zip(low, high))
            if math.dist(point, begin) >= goal.clear:
                return point
        raise EngineError("validation", reason="environment_targets")

    def forward(self, values, tip=None):
        """Where the reaching point is when the joints have these values. Free bodies are where they start."""
        part, point = tip or self.plan.tip
        frame = None
        for i in reversed(list(self.plan.line(part))):
            p, local = self.plan.scene.parts[i], self.plan.locals[i]
            if p.kind == "free":
                local = tuple((*row[:3], at) for row, at in zip(local, self.entities[i].position)) + (local[3],)
            frame = local if frame is None else times(frame, local)
            if p.joint:
                frame = times(frame, moved(p, values[i]))
        return place(frame, point)

    def begin(self):
        self.command = [min(self.plan.scene.parts[i].upper, max(self.plan.scene.parts[i].lower, self.first[i]))
                        for i, _ in self.plan.motors]
        self.waiting = deque([0] * self.settings.latency)
        self.push = self.failed = self.active = None
        self.fade, self.phase = [0.0] * len(self.plan.moves), [0.0] * len(self.plan.clips)
        self.happened = [False] * len(self.plan.events)
        self.fresh = []  # events of the present decision
        self.ended = None
        self.gaits = None  # of the reference controller: what each move does
        self.route = None  # of the reference controller: the aim it was made for, and motor values
        self.read()
        self.aim = self.aimed()
        self.distance = self.nearest = self.gap()

    def aimed(self):
        """What to go for now. With events it is the first one that can happen and does not lose."""
        plan, goal = self.plan, self.plan.goal
        if goal.kind == "reach":
            return Aim("point", *plan.tip, self.target)
        if goal.kind == "joint":
            return Aim("joint", plan.scene.joint(goal.joint), None, self.target)
        if goal.kind != "events":
            return None
        for i, (event, part, point) in enumerate(plan.events):
            when = event.when
            if event.ends == "lost" or self.happened[i] or not self.open(event):
                continue
            if when.kind == "zone":
                return Aim("point", part, point, when.center)
            if when.kind == "touch":
                own, other, at, _, _ = point
                return Aim("point", part, own, place(self.frame(other), at) if other is not None else at)
            if when.kind == "range":
                return Aim("joint", part, None, (when.lower + when.upper) / 2)
        return None

    def open(self, event):
        return event.after is None or self.happened[event.after]

    def notice(self, events):
        """Mark the events that happen in this tick. True when one of them ends the episode."""
        plan = self.plan
        if not plan.events or all(self.happened):
            return False
        table = self.snap.joints().tolist()
        frames = self.snap.matrices()
        pairs = [self.pair(e) for e in events if e.kind == "contact.enter"]
        for i, (event, part, point) in enumerate(plan.events):
            when = event.when
            if self.happened[i] or not self.open(event):
                continue
            if when.kind == "time":
                now = self.snap.stamp.tick * self.environment.timestep >= when.seconds - 1e-9
            elif when.kind == "range":
                now = when.lower <= table[self.row[part]][0] <= when.upper
            elif when.kind == "zone":
                at = place(rows(frames[self.row[part]].tolist()), point)
                now = all(abs(a - c) <= h for a, c, h in zip(at, when.center, when.half))
            else:
                one, two = point[3], point[4]
                now = any(a in one and b in two or a in two and b in one for a, b in pairs)
            if now:
                self.happened[i] = True
                self.fresh.append(i)
                if event.ends:
                    self.ended = event.ends
                    return True
        return False

    def copied(self, twin):
        twin.command, twin.waiting = list(self.command), deque(self.waiting)
        twin.fade, twin.phase = list(self.fade), list(self.phase)
        twin.happened, twin.fresh, twin.route = list(self.happened), list(self.fresh), self.route
        twin.gaits = self.gaits
        world = {h.slot: h for h in twin.snap.ids()}
        twin.handles = [world[h.slot] for h in self.handles]

    # ---- Motion ----

    def mask(self):
        out = [True]
        for (i, m), command in zip(self.plan.motors, self.command):
            p, lead = self.plan.scene.parts[i], command - self.table[self.row[i]][0]
            out += [command + m.step <= p.upper + 1e-12 and lead + m.step <= m.lead + 1e-12,
                    command - m.step >= p.lower - 1e-12 and lead - m.step >= -m.lead - 1e-12]
        return tuple(out + [True] * (len(self.environment.actions) - len(out)))

    def actuate(self, action):
        self.waiting.append(action)
        action = self.waiting.popleft()
        self.push = self.active = None
        if not action:
            return
        k, down = divmod(action - 1, 2)
        if k < len(self.command):
            i, m = self.plan.motors[k]
            p = self.plan.scene.parts[i]
            self.command[k] = min(p.upper, max(p.lower, self.command[k] + (-m.step if down else m.step)))
            return
        k -= len(self.command)
        for i, t in self.plan.thrusters:
            if k < len(t.axes) + len(t.turns):
                turn = k >= len(t.axes)
                axis = AXES[t.turns[k - len(t.axes)] if turn else t.axes[k]]
                size = min(1e4, (t.torque if turn else t.force) * self.settings.strength) * (-1 if down else 1)
                self.push = i, tuple(size if n == axis else 0.0 for n in range(3)), turn, t.own
                return
            k -= len(t.axes) + len(t.turns)
        self.active = 2 * k + down

    def clip(self, tick):
        """What the clips ask of the joints that no motor drives."""
        out = []
        for i, values, k, c in self.others:
            target = values[tick % len(values)]
            if self.active is not None or any(self.fade):
                still = target
                for (move, wanted), fade in zip(self.plan.moves, self.fade):
                    if fade and i in wanted:
                        at = self.phase[self.plan.clips.index(move.clip)]
                        whole, part = int(at), at - int(at)
                        one, two = wanted[i][whole % len(wanted[i])], wanted[i][(whole + 1) % len(wanted[i])]
                        target += fade * (one + part * (two - one) - still)
            out.append(Drive(self.handles[i], target, k, c, EFFORT))
        return out

    def go_on(self):
        """One tick of the moves: the chosen one plays and fades in, the others fade out."""
        for k, (move, _) in enumerate(self.plan.moves):
            step = self.environment.timestep / move.blend if move.blend else 1.0
            self.fade[k] = min(1.0, self.fade[k] + step) if k == self.active else max(0.0, self.fade[k] - step)
        over = math.fsum(self.fade)
        if over > 1:  # moves with different fades never ask for more than one pose
            self.fade = [f / over for f in self.fade]
        if self.active is not None:
            move = self.plan.moves[self.active][0]
            k = self.plan.clips.index(move.clip)
            self.phase[k] = (self.phase[k] + move.speed) % self.plan.beats[k]

    def pushed(self):
        """What the thruster of this decision does to its body."""
        if self.push is None:
            return ()
        i, vector, turn, own = self.push
        if own:
            vector = aim(self.unturned[i], vector)
        zero = 0.0, 0.0, 0.0
        return Force(self.handles[i], zero if turn else vector, vector if turn else zero, own),

    def forces(self):
        """The push of this decision and what the balance adds, as one force for each body."""
        if not self.held:
            return self.pushed()
        out, frames = self.balanced(), self.snap.matrices()
        if self.push is not None:
            i, vector, turn, own = self.push
            if own:
                vector = aim(self.turned(i, rows(frames[self.row[i]].tolist())), vector)
            both = out.setdefault(i, ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]))
            for k in range(3):
                both[turn][k] += vector[k]
        return self.bounded(out)

    def bounded(self, wanted):
        return tuple(Force(self.handles[i], tuple(max(-1e4, min(1e4, v)) for v in force),
                           tuple(max(-1e4, min(1e4, v)) for v in torque)) for i, (force, torque) in wanted.items())

    def assistance(self):
        """What the balance alone does to the bodies in the present state."""
        return self.bounded(self.balanced())

    def balanced(self):
        """Force and torque of the balance on each body that has one."""
        out, frames = {}, self.snap.matrices()
        spins = self.snap.spins().tolist()
        for i, b, mass, turning in self.held:
            now = self.turned(i, rows(frames[self.row[i]].tolist()))
            up = aim(now, (0.0, 0.0, 1.0))
            lift = min(b.lift, mass * self.settings.gravity)
            torque = [0.0, 0.0, 0.0]
            if b.torque:
                lean = cross(up, (0.0, 0.0, 1.0))
                size = math.hypot(*lean)
                angle = math.atan2(size, up[2])
                lean = tuple(v * angle / size for v in lean) if size > 1e-9 else (angle, 0.0, 0.0)
                spin = spins[self.row[i]]
                yaw = math.atan2(now[1][0], now[0][0]) if b.heading else 0.0
                wanted = [turning * (b.bandwidth**2 * lean[k] - 2 * b.bandwidth * spin[k]) for k in range(2)]
                wanted.append(turning * (-b.bandwidth**2 * yaw - 2 * b.bandwidth * spin[2]) if b.heading else 0.0)
                over = math.hypot(*wanted) / b.torque
                torque = [w / max(1.0, over) for w in wanted]
            out[i] = [lift * u for u in up], torque
        return out

    def commands(self, _action):
        if self.plan.moves:
            self.go_on()
        drives = [Drive(self.handles[i], target, k, c, limit) for (i, _), target, (k, c, limit) in
                  zip(self.plan.motors, self.command, self.gains)] + self.clip(self.snap.stamp.tick + 1)
        return self.forces(), (), drives

    # ---- Sensors ----

    def read(self):
        """Joint values and frames of this tick as plain numbers."""
        self.table = self.snap.joints().tolist()
        self.frames = self.snap.matrices()
        self.speeds = self.snap.velocities().tolist() if self.plan.moving else None
        self.spins = self.snap.spins().tolist() if self.plan.spinning else None

    def frame(self, part):
        return rows(self.frames[self.row[part]].tolist())

    def turned(self, part, frame=None):
        """How a part has turned since the start. Its own axes are those of the world then."""
        return times(frame or self.frame(part), self.unturned[part])

    def tip(self):
        return place(self.frame(self.aim.part), self.aim.point)

    def gap(self):
        """How far the goal is: metres, radians, or for survival the way to the nearest broken rule."""
        if self.aim is not None:
            if self.aim.kind == "point":
                return math.dist(self.tip(), self.aim.target)
            return abs(self.aim.target - self.table[self.row[self.aim.part]][0])
        if self.plan.goal.kind == "events":
            return 0.0
        worst = 0.0
        for i, r in self.plan.ranges:
            middle, half = (r.upper + r.lower) / 2, (r.upper - r.lower) / 2
            worst = max(worst, abs(self.table[self.row[i]][0] - middle) / half)
        for part, r in self.plan.tilts:
            worst = max(worst, self.lean(self.turned(part)) / r.limit)
        for (part, frame), r in self.plan.zones:
            at = place(self.frame(part), (frame[0][3], frame[1][3], frame[2][3]))
            worst = max(worst, *(abs(a - c) / h if h else 0.0 for a, c, h in zip(at, r.center, r.half)))
        return min(worst, 2.0)

    @staticmethod
    def lean(turned):
        """The angle between the up axis of a part and the vertical."""
        return math.atan2(math.hypot(turned[0][2], turned[1][2]), turned[2][2])

    def felt(self):
        """The further senses of the definition."""
        plan, out = self.plan, []
        for k, clip in enumerate(plan.clips):
            turn = 2 * math.pi * self.phase[k] / plan.beats[k]
            out += [math.sin(turn), math.cos(turn), math.fsum(f for (m, _), f in zip(plan.moves, self.fade) if m.clip == clip)]
        met = None
        for x in plan.definition.senses:
            if x.kind == "contact":
                if met is None:
                    met = [(self.slots[a.slot], self.slots[b.slot]) for a, b in self.world.contacts()[1]]
                own, body = plan.touch[x.object]
                out.append(float(any((a in own and b not in body) or (b in own and a not in body) for a, b in met)))
                continue
            part = plan.scene.mount(x.object).part
            now = self.turned(part)
            if x.kind == "tilt":  # the vertical in the axes of the body
                up = back(now, (0.0, 0.0, 1.0))
                size, angle = math.hypot(up[0], up[1]), self.lean(now)
                out += [-up[k] / size * angle if size > 1e-9 else 0.0 for k in (0, 1)]
            elif x.kind == "spin":
                out += back(now, self.spins[self.row[part]])
            elif x.kind == "velocity":
                out += back(now, self.speeds[self.row[part]])
            elif self.aim is not None and self.aim.kind == "point":
                away = [b - a for a, b in zip(self.tip(), self.aim.target)]
                flat = math.hypot(away[0], away[1])
                ahead = math.atan2(now[1][0], now[0][0])  # heading of its x axis
                c, s = math.cos(ahead), math.sin(ahead)
                near = min(1.0, flat / self.settings.tolerance) / flat if flat > 1e-9 else 0.0
                out += [(c * away[0] + s * away[1]) * near, (c * away[1] - s * away[0]) * near]
            else:
                out += [0.0, 0.0]
        return out

    def sense(self):
        plan, noise = self.plan, self.settings.noise
        self.read()
        values = {i: self.table[self.row[i]][0] for i in plan.sensed}
        out, steps = [], {i: k for k, (i, _) in enumerate(plan.motors)}
        for i in plan.sensed:
            out += [values[i], self.table[self.row[i]][1]]
            if i in steps:
                out.append(self.command[steps[i]] - values[i])
        for i, t in plan.thrusters:
            at, speed = self.frames[self.row[i]].tolist(), self.speeds[self.row[i]]
            if t.own:
                speed = back(self.turned(i), speed)
            for axis in t.axes:
                k = AXES[axis]
                out.append(speed[k])
                if "point" not in plan.aims:
                    out.append(at[4 * k + 3] - self.rest[i][k][3])
        out += self.felt()
        if self.aim is not None and self.aim.kind == "point":
            tip = self.tip()
            gap = tuple(b - a for a, b in zip(tip, self.aim.target))
            distance = math.sqrt(gap[0] ** 2 + gap[1] ** 2 + gap[2] ** 2)
            out += [*gap, distance]
            near = min(1.0, distance / (3 * self.settings.tolerance))
            unit = tuple(g / distance for g in gap) if distance > 1e-9 else (0.0, 0.0, 0.0)
            for i, m in plan.motors:
                out.append(self.pull(i, tip, unit) * m.step * near)
            if plan.definition.clearance and plan.goal.kind == "reach":
                hit = self.world.ray(tip, (0, 0, -1))
                out.append(RAY if hit is None else min(RAY, hit.distance))
        elif "point" in plan.aims:
            out += [0.0] * (4 + len(plan.motors))
        if "joint" in plan.aims:
            out.append(self.aim.target - self.table[self.row[self.aim.part]][0]
                       if self.aim is not None and self.aim.kind == "joint" else 0.0)
        out += [float(h) for h in self.happened]
        if noise:
            out = [v + noise * t.scale * float(self.rng.standard_normal()) if t.unit != "1" else v
                   for v, t in zip(out, self.environment.observation)]
        return tuple(out)

    def way(self, joint, tip):
        """How the reaching point moves for each unit of a joint."""
        if joint not in self.plan.lines[self.aim.part]:
            return 0.0, 0.0, 0.0
        frame, part = self.frame(joint), self.plan.scene.parts[joint]
        axis = aim(frame, part.axis)
        return axis if part.kind == "slide" else cross(axis, tuple(t - frame[k][3] for k, t in enumerate(tip)))

    def pull(self, joint, tip, unit):
        """The part of `way` that leads to the target."""
        way = self.way(joint, tip)
        return way[0] * unit[0] + way[1] * unit[1] + way[2] * unit[2]

    # ---- Score ----

    def broken(self, events):
        """The rule that these events or this state break, or None."""
        plan = self.plan
        if plan.fragile and any(e.kind == "contact.enter" and self.pair(e) not in self.resting
                                and not plan.fragile.isdisjoint(self.pair(e)) for e in events):
            return "collision"
        if plan.ranges:
            table = self.snap.joints().tolist()
            if any(not r.lower <= table[self.row[i]][0] <= r.upper for i, r in plan.ranges):
                return "out-of-range"
        if plan.zones or plan.tilts:
            frames = self.snap.matrices()
            for part, r in plan.tilts:
                if self.lean(self.turned(part, rows(frames[self.row[part]].tolist()))) > r.limit:
                    return "fallen"
            for (part, frame), r in plan.zones:
                at = place(rows(frames[self.row[part]].tolist()), (frame[0][3], frame[1][3], frame[2][3]))
                if any(abs(a - c) > h for a, c, h in zip(at, r.center, r.half)):
                    return "left-zone"
        return None

    def stop_tick(self, events):
        self.failed = self.broken(events)
        return self.failed is not None or self.notice(events)

    def score(self, action, events):
        self.read()
        w, goal = self.plan.definition.rewards, self.plan.goal.kind
        if self.fresh:  # another aim: progress starts again from here
            self.aim = self.aimed()
            self.distance = self.gap()
        elif self.aim is not None and self.plan.goal.kind == "events":
            self.aim = self.aimed()  # an object to touch may have moved
        before, self.distance = self.distance, self.gap()
        self.nearest = min(self.nearest, self.distance)
        inside = goal in ("reach", "joint") and self.distance <= self.settings.tolerance
        self.streak = self.streak + 1 if inside else 0
        outcome = self.failed
        if self.ended == "lost" and outcome is None:
            self.failed = outcome = "lost"
        elif outcome is None:
            outcome = self.ended
        if outcome is None and goal in ("reach", "joint") and self.streak >= self.plan.definition.dwell:
            outcome = "reached"
        if outcome is None and goal == "survive" and self.decisions >= self.settings.horizon:
            outcome = "survived"
        load = 0.0
        for (i, _), (_, _, limit) in zip(self.plan.motors, self.gains):
            load += (self.table[self.row[i]][2] / limit) ** 2
        load = load / len(self.gains) if self.gains else 0.0
        if self.plan.thrusters:
            load += 1.0 if self.push else 0.0
        progress = max(-10.0, min(10.0, before - self.distance))
        paid = {}
        if self.plan.events:
            made = [self.plan.events[i][0] for i in self.fresh]
            self.events += [(self.snap.stamp.tick, "event", e.name, "") for e in made]
            paid["events"] = math.fsum(e.reward for e in made if e.ends != "lost")
            self.fresh = []
        return {"progress": max(-3.0, min(3.0, w.progress * progress)),
                "success": w.success if outcome in self.wins else 0.0,
                "failure": -w.failure if self.failed else 0.0,
                "time": w.time if goal == "survive" else -w.time,
                "effort": -w.effort * min(load, 100.0), **paid}, outcome

    def name(self, handle):
        return self.plan.scene.parts[self.slots[handle.slot]].name

    def measures(self):
        parts = self.plan.scene.parts
        out = {"distance": self.distance, "nearest": self.nearest}
        out.update({f"{parts[i].name}.angle": self.table[self.row[i]][0] for i in self.plan.sensed})
        if self.aim is not None and self.aim.kind == "point":
            out.update({f"point.{a}": v for a, v in zip("xyz", self.tip())})
            out.update({f"target.{a}": v for a, v in zip("xyz", self.aim.target)})
        elif self.aim is not None:
            out["target"] = self.aim.target
        out.update({f"event.{i + 1}": float(h) for i, h in enumerate(self.happened)})
        return out

    # ---- Comparison controller ----

    def reference(self):
        """A rule-based controller without learning: close the gap, or look ahead to stay inside the rules."""
        self.observe()
        mask, plan = self.mask(), self.plan
        aim = self.aim
        if aim is None:
            return self.ahead(mask) if plan.goal.kind == "survive" else 0
        best, choice = 0.0, 0
        if plan.moves:  # what a move does only shows by trying it
            action = self.steer() if aim.kind == "point" else None
            return self.ahead(mask, AHEAD) if action is None else action
        if aim.kind == "point":
            if self.route is not None and self.route[0] == aim and self.gap() > 0.5 * self.settings.tolerance:
                action = self.detour(mask)  # halfway, a single joint could lead back again
                if action is not None:
                    return action
            tip = self.tip()
            gap = tuple(b - a for a, b in zip(tip, aim.target))
            ways = [self.way(i, tip) for i, _ in plan.motors]
            left = gap  # when every joint has caught up with its command
            for (i, _), way, command in zip(plan.motors, ways, self.command):
                lead = command - self.table[self.row[i]][0]
                left = tuple(g - w * lead for g, w in zip(left, way))
            best = math.hypot(*left) - 0.05 * self.settings.tolerance
            for k, ((i, m), way) in enumerate(zip(plan.motors, ways)):
                for down in (0, 1):
                    step = -m.step if down else m.step
                    then = math.hypot(*(g - w * step for g, w in zip(left, way)))
                    if then < best and mask[1 + 2 * k + down]:
                        best, choice = then, 1 + 2 * k + down
            if choice:
                return choice
            if plan.motors and math.hypot(*left) > 0.8 * self.settings.tolerance and (
                    self.route is None or self.route[0] != aim):
                self.route = aim, self.solve(aim)
                return self.detour(mask) or 0
            action, best = 1 + 2 * len(plan.motors), 0.0
            for i, t in plan.thrusters:
                mass = max(1e-3, sum(p.mass for j, p in enumerate(plan.scene.parts)
                                     if i in self.root(j)) * self.settings.mass)
                speeds, away = self.speeds[self.row[i]], gap
                if t.own:
                    now = self.turned(i)
                    speeds, away = back(now, speeds), back(now, gap)
                for axis in t.axes:
                    k, room = AXES[axis], t.force * self.settings.strength / mass
                    speed = speeds[k]
                    # Where the body stops if it brakes from now on decides which way to push.
                    stop = away[k] - speed * abs(speed) / (2 * room) - speed * plan.dt
                    if abs(stop) > max(best, 0.3 * self.settings.tolerance):
                        best, choice = abs(stop), action + (stop < 0)
                    action += 2
                action += 2 * len(t.turns)
            return choice
        part = aim.part
        gap = aim.target - self.table[self.row[part]][0]
        for k, (i, m) in enumerate(plan.motors):
            if i == part:
                lead = aim.target - self.command[k]
                action = 1 + 2 * k + (lead < 0)
                return action if abs(lead) > 0.5 * m.step and mask[action] else 0
        return self.ahead(mask) if abs(gap) > 0.5 * self.settings.tolerance else 0

    def heading(self):
        """The angle about the vertical that the aiming part has turned since the start."""
        now = self.turned(self.aim.part)
        return math.atan2(now[1][0] - now[0][1], now[0][0] + now[1][1])

    def tried(self):
        """What each move does in one decision, from trying it for a while: the way in own level axes, and the turn."""
        out = []
        for k in range(len(self.plan.moves)):
            twin = self.branch()
            action = len(self.environment.actions) - len(self.plan.moves) + k
            steps = max(8, math.ceil(TRIAL / self.plan.dt))
            x = y = turn = count = 0.0
            for n in range(steps):
                if twin.done:
                    break
                at, angle = twin.tip(), twin.heading()
                twin.step(action)
                if n < steps // 4:
                    continue  # it has to get going first
                then = twin.tip()
                dx, dy, c, s = then[0] - at[0], then[1] - at[1], math.cos(angle), math.sin(angle)
                x, y, turn = x + c * dx + s * dy, y + c * dy - s * dx, turn + wrapped(twin.heading() - angle)
                count += 1
            good = count and twin.failed is None  # a move that ends in a fall is no way to go
            out.append((x / count, y / count, turn / count) if good else (0.0, 0.0, 0.0))
        return out

    def steer(self):
        """Turn towards the target, then go. None when no move turns the creature, so that looking ahead has to do."""
        if self.gaits is None:
            self.gaits = self.tried()
        first = len(self.environment.actions) - len(self.plan.moves)
        left = max(range(len(self.gaits)), key=lambda k: self.gaits[k][2])
        right = min(range(len(self.gaits)), key=lambda k: self.gaits[k][2])
        speeds = [math.hypot(x, y) for x, y, _ in self.gaits]
        if self.gaits[left][2] < TURNING or self.gaits[right][2] > -TURNING or max(speeds) < 1e-3:
            return None
        gap = [b - a for a, b in zip(self.tip(), self.aim.target)]
        away, now, best = math.hypot(gap[0], gap[1]), self.heading(), None
        if away < 0.3 * self.settings.tolerance:  # what is left is height, and steering knows nothing of that
            return 0 if abs(gap[2]) < self.settings.tolerance else None
        for k, (x, y, _) in enumerate(self.gaits):
            if speeds[k] < 0.5 * max(speeds):
                continue
            off = wrapped(math.atan2(gap[1], gap[0]) - math.atan2(y, x) - now)
            turn = left if off > 0 else right
            cost = off / self.gaits[turn][2] + away / speeds[k]
            if best is None or cost < best[0]:
                best = cost, k, off, turn
        _, k, off, turn = best
        # Close by, the same angle misses by less. A step sways the body, so small angles say little.
        fine = max(0.25, 0.6 * abs(self.gaits[turn][2]), math.asin(min(1.0, 0.7 * self.settings.tolerance / away)))
        return first + (turn if abs(off) > fine else k)

    def detour(self, mask):
        """The way to a pose that solves the aim, for when no single joint brings the point closer, as with a
        stretched arm. None when the motors are there."""
        ways = []
        for k, ((_, m), wanted, command) in enumerate(zip(self.plan.motors, self.route[1], self.command)):
            left = (wanted - command) / m.step
            if abs(left) > 0.5:
                ways.append((abs(left), 1 + 2 * k + (left < 0)))
        return next((action for _, action in sorted(ways, reverse=True) if mask[action]), 0) if ways else None

    def solve(self, aim):
        """Motor values that bring the point to the target: a spread of poses, the best ones refined."""
        plan, parts = self.plan, self.plan.scene.parts
        motors = [i for i, _ in plan.motors]
        fixed = {i: self.table[self.row[i]][0] for i in plan.joints}
        low, high = (np.array([getattr(parts[i], side) for i in motors]) for side in ("lower", "upper"))

        def gap(pose):
            return np.subtract(aim.target, self.forward({**fixed, **dict(zip(motors, pose.tolist()))}, (aim.part, aim.point)))

        def miss(pose):
            return float(np.linalg.norm(gap(pose)))

        draws = np.random.default_rng(0)  # the same scene and target always give the same route
        poses = [np.array(self.command), *draws.uniform(low, high, (POSES, len(motors)))]
        best = None
        for pose in sorted(poses, key=miss)[:4]:
            off = miss(pose)
            for _ in range(30):  # damped least squares inside the limits
                nudge = 1e-4 * (high - low)
                here = gap(pose)
                ways = np.array([(here - gap(pose + np.eye(len(motors))[k] * nudge[k])) / nudge[k] if nudge[k] else 0 * here
                                 for k in range(len(motors))]).T
                step = ways.T @ np.linalg.solve(ways @ ways.T + 1e-4 * np.eye(3), here)
                trials = [np.clip(pose + step * f, low, high) for f in (1.0, 0.3, 0.1)]
                found = min(trials, key=miss)
                if miss(found) > 0.95 * off:
                    break
                pose, off = found, miss(found)
            if best is None or off < best[0]:
                best = off, pose
            if off < 0.25 * self.settings.tolerance:
                break
        return best[1].tolist()

    def root(self, part):
        return set(self.plan.line(part)) | {part}

    def ahead(self, mask, depth=6):
        """Try every legal action once, then hold, and keep the one that ends best. A move goes on while it is tried."""
        best, choice = None, 0
        moves = len(mask) - len(self.plan.moves)
        for action, legal in enumerate(mask):
            if not legal:
                continue
            twin = self.branch()
            total, worst = 0.0, 0.0
            for k in range(depth):
                if twin.done:
                    break
                twin.step(action if k == 0 or action >= moves else 0)
                worst = max(worst, twin.distance)
                total += twin.distance
            value = (twin.failed is not None, twin.distance + 0.2 * total / depth, worst)
            if best is None or value < best:
                best, choice = value, action
        return choice


# ---- Registry ----

# By full identity and by short name. An environment stays as long as a project or a job holds its class.
_known, _named, _lock = WeakValueDictionary(), WeakValueDictionary(), threading.Lock()


def register(compiled: Compiled):
    """Make an environment usable in this process, for as long as the caller keeps the returned class."""
    with _lock:
        found = _known.get(compiled.key)
        if found is None:
            plan = Plan(compiled)
            found = type("Authored", (Authored,), {"plan": plan, "environment": plan.environment})
            _known[compiled.key] = _named[compiled.task] = found
        return found


def task_class(parameters):
    return _held(_known.get(parameters.environment))


def task_named(task):
    return _held(_named.get(task))


def _held(found):
    if found is None:
        raise EngineError("reference", reason="environment_missing")
    return found
