"""Tasks made from a user-defined environment: a scene, motors or thrusters, a goal and rules.

Observations, actions and rewards follow from the definition alone. Numbers that decide anything
are computed one by one, so an episode repeats bit for bit on the same build.
"""

import math
import threading
from collections import deque
from weakref import WeakValueDictionary

from .. import _native as native
from .._native import Drive, Edit, Force
from ..domain.contracts.authored import Compiled
from ..domain.contracts.environment import Action, AuthoredParameters, Environment, Term
from ..utils.engine_errors import EngineError
from .scene import build
from .tasks import ENGINE, Task

TRIES = 400  # draws of one target
AXES = {"x": 0, "y": 1, "z": 2}
RAY = 1.0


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
                    *((d.goal.joint,) if d.goal.kind == "joint" else ())):
            if self.scene.joint(oid) not in sensed:
                sensed.append(self.scene.joint(oid))
        self.sensed = sensed
        self.ranges = [(self.scene.joint(r.joint), r) for r in d.rules if r.kind == "range"]
        self.zones = [(self.mounted(r.object), r) for r in d.rules if r.kind == "zone"]
        self.fragile = {i for r in d.rules if r.kind == "contact" for o in r.objects for i in self.scene.solids(o)}
        self.goal = d.goal
        self.tip = None
        if d.goal.kind == "reach":
            part, frame = self.mounted(d.goal.object)
            self.tip = part, place(frame, d.goal.point)
        self.above = {i for i in self.line(self.tip[0])} if self.tip else set()
        self.free = [i for i, p in enumerate(parts) if p.kind == "free"]
        self.joints = [i for i, p in enumerate(parts) if p.joint]
        # What is worth full scale: the size of the place where targets are.
        self.reach = max(0.25, *(2 * h for h in d.goal.half)) / 2 if d.goal.kind == "reach" else 1.0
        self.environment = self.describe()

    def mounted(self, oid):
        mount = self.scene.mount(oid)
        return mount.part, rigid(mount.position, mount.rotation)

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
            for axis in t.axes:
                terms.append(Term(name=f"{parts[i].name}.v{axis}", unit="m/s", scale=1.0))
                if d.goal.kind != "reach":
                    terms.append(Term(name=f"{parts[i].name}.{axis}", unit="m", scale=1.0))
                for way, sign in (("up", "+"), ("down", "-")):
                    actions.append(Action(name=f"{parts[i].name}.{axis}-{way}",
                                          label=f"Push {self.title(t.body)} {axis.upper()}{sign}"))
        if d.goal.kind == "reach":
            terms += [Term(name=f"target.d{a}", unit="m", scale=self.reach) for a in "xyz"]
            terms.append(Term(name="target.distance", unit="m", scale=self.reach))
            for i, m in self.motors:
                turns = parts[i].kind == "hinge"
                terms.append(Term(name=f"{parts[i].name}.approach", unit="m", scale=max(1e-3, m.step * (
                    2 * self.reach if turns else 1.0))))
            if d.clearance:
                terms.append(Term(name="clearance.down", unit="m", scale=RAY))
        elif d.goal.kind == "joint":
            p = parts[self.scene.joint(d.goal.joint)]
            terms.append(Term(name="target.error", unit="rad" if p.kind == "hinge" else "m",
                              scale=max(1e-3, min(1.0, (p.upper - p.lower) / 4))))
        if len(terms) > 64:
            raise EngineError("validation", reason="environment_rules")
        wins = {"reach": "reached", "joint": "reached", "survive": "survived"}[d.goal.kind]
        kinds = {"contact": "collision", "range": "out-of-range", "zone": "left-zone"}
        losses = dict.fromkeys(kinds[r.kind] for r in d.rules)
        return Environment(
            id=self.compiled.task, version=1, engine=ENGINE, timestep=1 / d.rate, substeps=4,
            decision_ticks=d.decision_ticks, observation=tuple(terms), actions=tuple(actions),
            reward=("progress", "success", "failure", "time", "effort"),
            outcomes=tuple(dict.fromkeys((wins, *losses, "timeout"))), origin=self.compiled.key,
            limits="Rigid solids with the box, sphere or convex colliders of the scene. Ideal joints with the given "
                   "damping. Motors are position servos with an effort limit and cancel gravity on their own joint.")

    def title(self, oid):
        return self.scene.mount(oid).name[:40]


class Authored(Task):
    """One user-defined environment. `task_class` makes a subclass that knows its plan."""

    parameters = AuthoredParameters
    plan: Plan
    wins = ("reached", "survived")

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
        world, self.handles, self.entities = build(parts, config=config, mass=s.mass, friction=s.friction,
                                                   damping=d.damping)
        world.start()
        snap = world.snapshot()
        self.slots = {h.slot: i for i, h in enumerate(self.handles)}
        order = [self.slots[h.slot] for h in snap.ids()]
        self.row = {part: row for row, part in enumerate(order)}
        table = snap.joints().tolist()
        poses = snap.matrices().tolist()
        self.rest = {i: rows(poses[self.row[i]]) for i in range(len(parts))}
        self.gains = []
        for i, m in self.plan.motors:
            inertia = table[self.row[i]][3]
            self.gains.append((min(1e6, inertia * m.bandwidth**2), min(1e6, 2 * inertia * m.bandwidth),
                               m.effort * s.strength))
        # What rests on something when the scene starts may keep touching it.
        hold = [Drive(self.handles[i], parts[i].value, k, c, limit)
                for (i, _), (k, c, limit) in zip(self.plan.motors, self.gains)]
        begun = world.step(snap.stamp, 2, (), (), hold)
        self.resting = {self.pair(e) for e in (*snap.events, *begun.events) if e.kind == "contact.enter"}
        world.stop()
        return world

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

    def forward(self, values):
        """Where the reaching point is when the joints have these values. Free bodies are where they start."""
        part, point = self.plan.tip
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
        self.push = self.failed = None
        self.read()
        self.distance = self.nearest = self.gap()

    def copied(self, twin):
        twin.command, twin.waiting = list(self.command), deque(self.waiting)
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
        self.push = None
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
            if k < len(t.axes):
                force = [0.0, 0.0, 0.0]
                force[AXES[t.axes[k]]] = min(1e4, t.force * self.settings.strength) * (-1 if down else 1)
                self.push = Force(self.handles[i], tuple(force))
                return
            k -= len(t.axes)

    def commands(self, _action):
        drives = [Drive(self.handles[i], target, k, c, limit) for (i, _), target, (k, c, limit) in
                  zip(self.plan.motors, self.command, self.gains)]
        return (self.push,) if self.push else (), (), drives

    # ---- Sensors ----

    def read(self):
        """Joint values and frames of this tick as plain numbers."""
        self.table = self.snap.joints().tolist()
        self.frames = self.snap.matrices().tolist()
        self.speeds = self.snap.velocities().tolist() if self.plan.thrusters else None

    def frame(self, part):
        return rows(self.frames[self.row[part]])

    def tip(self):
        part, point = self.plan.tip
        return place(self.frame(part), point)

    def gap(self):
        """How far the goal is: metres, radians, or for survival the way to the nearest broken rule."""
        if self.plan.goal.kind == "reach":
            return math.dist(self.tip(), self.target)
        if self.plan.goal.kind == "joint":
            return abs(self.target - self.table[self.row[self.plan.scene.joint(self.plan.goal.joint)]][0])
        worst = 0.0
        for i, r in self.plan.ranges:
            middle, half = (r.upper + r.lower) / 2, (r.upper - r.lower) / 2
            worst = max(worst, abs(self.table[self.row[i]][0] - middle) / half)
        for (part, frame), r in self.plan.zones:
            at = place(self.frame(part), (frame[0][3], frame[1][3], frame[2][3]))
            worst = max(worst, *(abs(a - c) / h if h else 0.0 for a, c, h in zip(at, r.center, r.half)))
        return min(worst, 2.0)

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
            at = self.frames[self.row[i]]
            for axis in t.axes:
                k = AXES[axis]
                out.append(self.speeds[self.row[i]][k])
                if plan.goal.kind != "reach":
                    out.append(at[4 * k + 3] - self.rest[i][k][3])
        if plan.goal.kind == "reach":
            tip = self.tip()
            gap = tuple(b - a for a, b in zip(tip, self.target))
            distance = math.sqrt(gap[0] ** 2 + gap[1] ** 2 + gap[2] ** 2)
            out += [*gap, distance]
            near = min(1.0, distance / (3 * self.settings.tolerance))
            unit = tuple(g / distance for g in gap) if distance > 1e-9 else (0.0, 0.0, 0.0)
            for i, m in plan.motors:
                out.append(self.pull(i, tip, unit) * m.step * near)
            if plan.definition.clearance:
                hit = self.world.ray(tip, (0, 0, -1))
                out.append(RAY if hit is None else min(RAY, hit.distance))
        elif plan.goal.kind == "joint":
            out.append(self.target - self.table[self.row[plan.scene.joint(plan.goal.joint)]][0])
        if noise:
            out = [v + noise * t.scale * float(self.rng.standard_normal())
                   for v, t in zip(out, self.environment.observation)]
        return tuple(out)

    def way(self, joint, tip):
        """How the reaching point moves for each unit of a joint."""
        if joint not in self.plan.above:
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
        if plan.zones:
            frames = self.snap.matrices().tolist()
            for (part, frame), r in plan.zones:
                at = place(rows(frames[self.row[part]]), (frame[0][3], frame[1][3], frame[2][3]))
                if any(abs(a - c) > h for a, c, h in zip(at, r.center, r.half)):
                    return "left-zone"
        return None

    def stop_tick(self, events):
        self.failed = self.broken(events)
        return self.failed is not None

    def score(self, action, events):
        self.read()
        w, goal = self.plan.definition.rewards, self.plan.goal.kind
        before, self.distance = self.distance, self.gap()
        self.nearest = min(self.nearest, self.distance)
        inside = goal != "survive" and self.distance <= self.settings.tolerance
        self.streak = self.streak + 1 if inside else 0
        outcome = self.failed
        if outcome is None and goal != "survive" and self.streak >= self.plan.definition.dwell:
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
        return {"progress": max(-3.0, min(3.0, w.progress * progress)),
                "success": w.success if outcome in self.wins else 0.0,
                "failure": -w.failure if self.failed else 0.0,
                "time": w.time if goal == "survive" else -w.time,
                "effort": -w.effort * min(load, 100.0)}, outcome

    def name(self, handle):
        return self.plan.scene.parts[self.slots[handle.slot]].name

    def measures(self):
        parts = self.plan.scene.parts
        out = {"distance": self.distance, "nearest": self.nearest}
        out.update({f"{parts[i].name}.angle": self.table[self.row[i]][0] for i in self.plan.sensed})
        if self.plan.tip:
            out.update({f"point.{a}": v for a, v in zip("xyz", self.tip())})
            out.update({f"target.{a}": v for a, v in zip("xyz", self.target)})
        elif self.plan.goal.kind == "joint":
            out["target"] = self.target
        return out

    # ---- Comparison controller ----

    def reference(self):
        """A rule-based controller without learning: close the gap, or look ahead to stay inside the rules."""
        self.observe()
        mask, plan = self.mask(), self.plan
        if plan.goal.kind == "survive":
            return self.ahead(mask)
        best, choice = 0.0, 0
        if plan.goal.kind == "reach":
            tip = self.tip()
            gap = tuple(b - a for a, b in zip(tip, self.target))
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
            action, best = 1 + 2 * len(plan.motors), 0.0
            for i, t in plan.thrusters:
                mass = max(1e-3, sum(p.mass for j, p in enumerate(plan.scene.parts)
                                     if i in self.root(j)) * self.settings.mass)
                for axis in t.axes:
                    k, room = AXES[axis], t.force * self.settings.strength / mass
                    speed = self.speeds[self.row[i]][k]
                    # Where the body stops if it brakes from now on decides which way to push.
                    stop = gap[k] - speed * abs(speed) / (2 * room) - speed * plan.dt
                    if abs(stop) > max(best, 0.3 * self.settings.tolerance):
                        best, choice = abs(stop), action + (stop < 0)
                    action += 2
            return choice
        part = plan.scene.joint(plan.goal.joint)
        gap = self.target - self.table[self.row[part]][0]
        for k, (i, m) in enumerate(plan.motors):
            if i == part:
                lead = self.target - self.command[k]
                action = 1 + 2 * k + (lead < 0)
                return action if abs(lead) > 0.5 * m.step and mask[action] else 0
        return self.ahead(mask) if abs(gap) > 0.5 * self.settings.tolerance else 0

    def root(self, part):
        return set(self.plan.line(part)) | {part}

    def ahead(self, mask, depth=6):
        """Try every legal action once, then hold, and keep the one that ends best."""
        best, choice = None, 0
        for action, legal in enumerate(mask):
            if not legal:
                continue
            twin = self.branch()
            total, worst = 0.0, 0.0
            for k in range(depth):
                if twin.done:
                    break
                twin.step(action if k == 0 else 0)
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
