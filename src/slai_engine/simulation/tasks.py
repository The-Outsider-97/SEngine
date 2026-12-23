"""Registered native tasks: deterministic reset, step, measurement and speculative branches.

A task owns its native world. The world is never an authored scene, and nothing here
accepts code, file names or free-form physics from a caller.
"""

import math
from hashlib import sha256

import numpy as np

from .. import _native as native
from .._native import Conflict, Drive, Edit, Entity, Force
from ..domain.contracts.environment import (
    Action, DropParameters, Environment, Instant, ReachParameters, Term, scenario_hash,
)
from .scenario import drop

ENGINE = "mujoco-3.3.7"


class Task:
    """Common episode rules. Subclasses supply the world, the sensors and the scoring."""

    environment: Environment
    parameters: type
    watch = None  # called with the task after every native tick, for display only

    def __init__(self, parameters=None):
        self.settings = parameters or self.parameters()
        if type(self.settings) is not self.parameters:
            raise ValueError("parameters of another task")
        self.scenario = scenario_hash(self.environment, self.settings)
        self.world = self.build()
        self.seed = None

    # ---- Episode ----

    def reset(self, seed):
        """Start the episode that `seed` defines. Same seed and settings, same episode."""
        if type(seed) is not int or not 0 <= seed < 2**31:
            raise ValueError("seed")
        self.seed = seed
        self.rng = np.random.default_rng([seed, 7])
        self.world.stop()
        self.prepare(np.random.default_rng([seed, 3]))
        self.world.start()
        self.snap = self.world.snapshot()
        self.decisions, self.streak, self.done, self.outcome = 0, 0, False, None
        self.actions, self.totals = [], dict.fromkeys(self.environment.reward, 0.0)
        self.features = None
        self.events = []
        self.begin()
        features = self.observe()
        self.trail = sha256(f"{self.scenario} {seed}".encode())
        self.follow(None, 0.0, features)
        return features

    def step(self, action, stamp=None):
        """Execute one legal action and measure its consequence."""
        if self.seed is None or self.done:
            raise Conflict("no running episode")
        if stamp is not None and stamp != self.instant():
            raise Conflict("stale action")
        if type(action) is not int or not 0 <= action < len(self.environment.actions) or not self.mask()[action]:
            raise ValueError("illegal action")
        self.actuate(action)
        events = []
        for _ in range(self.environment.decision_ticks):
            self.snap = self.world.step(self.snap.stamp, 1, *self.commands(action))
            events += self.snap.events
            if self.watch:
                self.watch(self)
            if self.stop_tick(self.snap.events):
                break
        self.events = [(e.tick, e.kind, self.name(e.a), self.name(e.b)) for e in events]
        self.actions.append(action)
        self.decisions += 1
        terms, self.outcome = self.score(action, events)
        for name, value in terms.items():
            self.totals[name] += value
        reward = math.fsum(terms.values())
        if not math.isfinite(reward):
            raise native.NativeError("non-finite reward")
        truncated = self.outcome is None and self.decisions >= self.settings.horizon
        if truncated:
            self.outcome = "timeout"
        self.done = self.outcome is not None
        self.features = None
        self.follow(action, reward, self.observe())
        return reward, terms, self.done and not truncated, truncated

    def branch(self):
        """An independent copy that continues from this exact state."""
        if self.seed is None:
            raise Conflict("no running episode")
        twin = object.__new__(type(self))
        twin.__dict__.update(self.__dict__)
        twin.world = self.world.fork()
        twin.snap = twin.world.snapshot()
        twin.rng = np.random.default_rng()
        twin.rng.bit_generator.state = self.rng.bit_generator.state
        twin.watch = None
        twin.actions, twin.totals = list(self.actions), dict(self.totals)
        twin.trail = self.trail.copy()
        self.copied(twin)
        return twin

    def copied(self, twin):
        """Give a branch its own mutable task state."""

    def begin(self):
        pass

    def actuate(self, action):
        pass

    def stop_tick(self, events):
        return False

    # ---- Readings ----

    def instant(self):
        s = self.snap.stamp
        return Instant(world=s.world, run=s.run, revision=s.revision, tick=s.tick)

    def name(self, handle):
        return next(p.component.instance for p in self.snap.poses if p.id == handle)

    def observe(self):
        """Scaled features of the present state in the order of the environment's observation terms.

        Sensor noise is drawn once per decision, so asking twice gives the same answer.
        """
        if self.features is None:
            self.features = self.measure()
        return self.features

    def measure(self):
        self.raw = raw = self.sense()
        terms = self.environment.observation
        if len(raw) != len(terms) or not all(math.isfinite(v) for v in raw):
            raise native.NativeError("invalid observation")
        return tuple(max(-t.limit, min(t.limit, v / t.scale)) for v, t in zip(raw, terms))

    def digest(self):
        """Exact fingerprint of the dynamic state, for replay checks."""
        h = sha256(np.asarray(self.snap.matrices(), "<f8").tobytes())
        h.update(np.asarray(self.snap.velocities(), "<f8").tobytes())
        h.update(np.asarray(self.snap.joints()[:, :2], "<f8").tobytes())
        return h.hexdigest()

    def follow(self, action, reward, features):
        """Extend the trajectory fingerprint. It keeps a constant size however long the episode is."""
        self.trail.update(bytes.fromhex(self.digest()))
        self.trail.update(np.asarray((*features, reward), "<f8").tobytes())
        self.trail.update(repr((action, self.mask(), self.events, self.outcome)).encode())

    @property
    def trajectory(self):
        """Fingerprint of everything that happened: states, contacts, observations, actions, rewards and ending."""
        return self.trail.hexdigest()

    @property
    def success(self):
        return self.outcome in self.wins


def body(name, shape="box", at=(0, 0, 0), half=(0.1, 0.1, 0.1), **values):
    out = Entity()
    out.instance, out.shape, out.position, out.size = name, shape, tuple(at), tuple(half)
    for key, value in values.items():
        setattr(out, key, value)
    return out


class Reach(Task):
    """The library robot arm on its plinth, next to the crate, moving its gripper to a target.

    Link lengths, rest pose, joint axes and limits equal the robot_arm asset in the test
    cell. Masses, torque limits and the box colliders are engineering estimates.
    """

    LINKS = (0.66, 0.52, 0.35)  # shoulder to elbow, elbow to wrist, wrist to grip point
    REST = tuple(math.radians(v) for v in (58, -84, -58))
    LIMITS = tuple(math.radians(v) for v in (80, 135, 120))
    PIVOT = (0.0, 0.83)  # x and z of the shoulder in the test cell
    COLLIDERS = ((0.38, (0.27, 0.09, 0.088)), (0.27, (0.20, 0.08, 0.075)), (0.21, (0.15, 0.075, 0.06)))
    MASS = (14.0, 8.0, 3.0)
    TORQUE = (400.0, 200.0, 60.0)
    GAINS = ((6000.0, 600.0), (2500.0, 220.0), (400.0, 26.0))  # N m/rad and N m s/rad
    JOINTS = ("shoulder", "elbow", "wrist")
    TURN = 0.06  # rad per decision
    LAG = 0.30  # largest lead of the command over the joint
    DWELL = 3  # consecutive decisions inside the tolerance
    RAY = 1.0

    parameters = ReachParameters
    wins = ("reached",)
    environment = Environment(
        id="arm-reach", version=1, engine=ENGINE, timestep=1 / 60, substeps=4, decision_ticks=6,
        observation=(
            *(Term(name=f"{j}.angle", unit="rad", scale=2.0) for j in JOINTS),
            *(Term(name=f"{j}.rate", unit="rad/s", scale=2.0) for j in JOINTS),
            *(Term(name=f"{j}.lead", unit="rad", scale=0.2) for j in JOINTS),
            Term(name="target.dx", unit="m", scale=0.5),
            Term(name="target.dz", unit="m", scale=0.5),
            Term(name="target.distance", unit="m", scale=0.5),
            *(Term(name=f"{j}.approach", unit="m", scale=0.1) for j in JOINTS),
            Term(name="clearance.down", unit="m", scale=1.0),
        ),
        actions=(Action(name="hold", label="Hold"),
                 *(Action(name=f"{j}.{way}", label=f"{j.capitalize()} {way}") for j in JOINTS for way in ("up", "down"))),
        reward=("progress", "reached", "collision", "time", "effort"),
        outcomes=("reached", "collision", "timeout"),
        limits="Planar motion of three joints. Box colliders. Rigid links and ideal joints without friction or "
               "backlash. Motor servo with torque limits and bias compensation. Not a model of a specific product.",
    )

    def build(self):
        config = native.Config()
        config.dt, config.substeps = self.environment.timestep, self.environment.substeps
        config.gravity = (0, 0, -self.settings.gravity)
        world = native.Runtime(config)
        fixed = [
            body("floor", at=(0.9, 0, -0.05), half=(4.5, 3.5, 0.05)),
            body("plinth", at=(0, 0, 0.125), half=(0.575, 0.575, 0.125)),
            body("pedestal", at=(0, 0, 0.46), half=(0.15, 0.13, 0.21)),
            body("crate", at=(1.12, -0.12, 0.2), half=(0.3, 0.2, 0.2)),
        ]
        handles = world.apply(world.snapshot().stamp, [Edit(None, e) for e in fixed])
        parent, pivot, before = handles[2], np.array((0, 0, self.PIVOT[1] - 0.46)), None
        self.joints = []
        for i, name in enumerate(self.JOINTS):
            middle, half = self.COLLIDERS[i]
            tilt = self.REST[i]
            along = np.array((math.cos(tilt), math.sin(tilt), 0))
            if i == 0:  # the arm moves in the vertical X-Z plane
                along = np.array((math.cos(tilt), 0, math.sin(tilt)))
            else:
                pivot = np.array((self.LINKS[i - 1] - before, 0, 0))
            link = body(name, at=pivot + middle * along, half=half, hinge=True, parent=parent,
                        rotation=(math.pi / 2 if i == 0 else 0, 0, tilt), axis=(0, 0, 1), anchor=(-middle, 0, 0),
                        limit=self.LIMITS[i], mass=self.MASS[i] + (self.settings.payload if i == 2 else 0))
            parent = world.apply(world.snapshot().stamp, [Edit(None, link)])[0]
            self.joints.append(parent)
            before = middle
        self.marker = body("target", "sphere", half=(self.settings.tolerance,) * 3, trigger=True)
        self.mark = world.apply(world.snapshot().stamp, [Edit(None, self.marker)])[0]
        self.rows = {p.component.instance: i for i, p in enumerate(world.snapshot().poses)}
        return world

    @classmethod
    def points(cls, angles):
        """Elbow, wrist and grip point of the exact arm geometry, as (x, z)."""
        out, at, turn = [], np.array(cls.PIVOT), 0.0
        for length, rest, angle in zip(cls.LINKS, cls.REST, angles):
            turn += rest + angle
            at = at + length * np.array((math.cos(turn), math.sin(turn)))
            out.append(at)
        return out

    def prepare(self, rng):
        """A target the arm can reach, from a legal arm pose clear of the cell."""
        rest = self.points((0, 0, 0))[2]
        for _ in range(1000):
            angles = rng.uniform((-0.75, -1.0, -1.0), (0.75, 1.2, 1.2))
            elbow, wrist, grip = self.points(angles)
            low = min(wrist[1], grip[1])
            if (0.5 <= grip[0] <= 1.4 and low >= 0.62 and grip[1] <= 1.7 and wrist[0] >= 0.35
                    and np.hypot(*(grip - rest)) >= 0.2):
                break
        else:
            raise native.NativeError("no reachable target")
        self.goal = grip
        self.marker.position = (float(grip[0]), 0.0, float(grip[1]))
        self.world.apply(self.world.snapshot().stamp, [Edit(self.mark, self.marker)])

    def begin(self):
        self.command = [0.0, 0.0, 0.0]
        self.nearest = self.distance = self.measure_distance()

    def copied(self, twin):
        twin.command = list(self.command)
        world = twin.snap.stamp.world
        ids = {(p.id.slot): p.id for p in twin.snap.poses}
        assert all(h.world == world for h in ids.values())
        twin.joints = [ids[h.slot] for h in self.joints]
        twin.mark = ids[self.mark.slot]

    # ---- Motion ----

    def mask(self):
        out, angles = [True], self.angles()
        for i, limit in enumerate(self.LIMITS):
            lead = self.command[i] - angles[i]
            out += [self.command[i] + self.TURN <= limit and lead + self.TURN <= self.LAG,
                    self.command[i] - self.TURN >= -limit and lead - self.TURN >= -self.LAG]
        return tuple(out)

    def actuate(self, action):
        if action:
            self.command[(action - 1) // 2] += self.TURN if action % 2 else -self.TURN

    def commands(self, _action):
        scale = self.settings.torque
        return (), (), [Drive(h, target, k, c, limit * scale) for h, target, (k, c), limit in
                        zip(self.joints, self.command, self.GAINS, self.TORQUE)]

    # ---- Sensors ----

    def pose(self, name):
        return self.snap.poses[self.rows[name]]

    def angles(self):
        values = self.snap.joints()
        return [float(values[self.rows[j], 0]) for j in self.JOINTS]

    def grip(self):
        """Grip point measured from the simulated hand, in world metres."""
        m = np.array(self.pose("wrist").world).reshape(4, 4)
        return (m @ (self.LINKS[2] - self.COLLIDERS[2][0], 0, 0, 1))[:3]

    def measure_distance(self):
        grip = self.grip()
        return float(math.hypot(grip[0] - self.goal[0], grip[1], grip[2] - self.goal[1]))

    def sense(self):
        angles = self.angles()
        if self.settings.noise:
            angles = [a + self.settings.noise * float(self.rng.standard_normal()) for a in angles]
        rates = [self.pose(j).rate for j in self.JOINTS]
        lead = [c - a for c, a in zip(self.command, angles)]
        points = [np.array(self.PIVOT), *self.points(angles)]
        gap = self.goal - points[3]
        distance = float(np.hypot(*gap))
        # How far a small turn of each joint moves the grip point towards the target.
        unit = gap / distance if distance > 1e-9 else np.zeros(2)
        near = min(1.0, distance / 0.15)
        approach = []
        for i in range(3):
            arm = points[3] - points[i]
            approach.append(float(np.dot((-arm[1], arm[0]), unit)) * near * self.TURN)
        grip = self.grip()
        hit = self.world.ray((grip[0], 0.0, grip[2]), (0, 0, -1))
        clear = self.RAY if hit is None else min(self.RAY, hit.distance)
        return (*angles, *rates, *lead, float(gap[0]), float(gap[1]), distance, *approach, clear)

    # ---- Score ----

    def stop_tick(self, events):
        return any(e.kind == "contact.enter" for e in events)

    def score(self, action, events):
        before, self.distance = self.distance, self.measure_distance()
        self.nearest = min(self.nearest, self.distance)
        inside = self.distance <= self.settings.tolerance
        self.streak = self.streak + 1 if inside else 0
        hit = self.stop_tick(events)
        outcome = "collision" if hit else "reached" if self.streak >= self.DWELL else None
        load = sum((self.pose(j).effort / t) ** 2 for j, t in zip(self.JOINTS, self.TORQUE)) / 3
        # Progress is a difference of potentials: moving back and forth earns nothing.
        return {"progress": 2.0 * (before - self.distance), "reached": 1.0 if outcome == "reached" else 0.0,
                "collision": -1.0 if hit else 0.0, "time": -0.01, "effort": -0.002 * load}, outcome

    def measures(self):
        grip = self.grip()
        return {"grip.x": float(grip[0]), "grip.z": float(grip[2]), "distance": self.distance,
                "nearest": self.nearest, **{f"{j}.angle": a for j, a in zip(self.JOINTS, self.angles())},
                **{f"{j}.effort": self.pose(j).effort for j in self.JOINTS}}

    def reference(self):
        """Hand-written comparison controller: the joint turn that closes the gap fastest."""
        self.observe()
        approach = self.raw[12:15]
        mask = self.mask()
        best, choice = 0.004, 0
        for i, gain in enumerate(approach):
            action = 1 + 2 * i + (gain < 0)
            if abs(gain) > best and mask[action]:
                best, choice = abs(gain), action
        return choice


class Drop(Task):
    """The native drop fixture. Side forces steer the falling ball onto a target line."""

    parameters = DropParameters
    wins = ("on-target",)
    environment = Environment(
        id="drop-target", version=1, engine=ENGINE, timestep=1 / 60, substeps=4, decision_ticks=1,
        observation=(Term(name="target.dx", unit="m", scale=0.3), Term(name="ball.vx", unit="m/s", scale=1.0),
                     Term(name="ball.z", unit="m", scale=1.0), Term(name="ball.vz", unit="m/s", scale=4.0),
                     Term(name="landing.error", unit="m", scale=0.15)),
        actions=(Action(name="hold", label="Hold"), Action(name="left", label="Push left"),
                 Action(name="right", label="Push right")),
        reward=("progress", "landed"), outcomes=("on-target", "missed", "timeout"),
        limits="One rigid sphere of 1 kg without air drag, pushed along X. The landing estimate is ballistic.",
    )

    def build(self):
        world = drop(gravity=self.settings.gravity)
        self.ball = world.snapshot().poses[1].id
        return world

    def prepare(self, rng):
        self.goal = float(rng.choice((-1, 1)) * rng.uniform(0.1, 0.6))

    def copied(self, twin):
        twin.ball = twin.snap.poses[1].id

    def begin(self):
        self.distance = abs(self.landing() - self.goal)

    def mask(self):
        return True, True, True

    def commands(self, action):
        return ([Force(self.ball, ((0.0, -1.0, 1.0)[action] * self.settings.force, 0, 0))],)

    def landing(self):
        """Where the ball would first touch the floor without further pushes."""
        p = self.snap.poses[1]
        fall = max(0.0, p.world[11] - 0.1)
        g, v = self.settings.gravity, p.velocity[2]
        return p.world[3] + p.velocity[0] * (v + math.sqrt(v * v + 2 * g * fall)) / g

    def sense(self):
        p = self.snap.poses[1]
        return (self.goal - p.world[3], p.velocity[0], p.world[11], p.velocity[2], self.goal - self.landing())

    def stop_tick(self, events):
        return any(e.kind == "contact.enter" for e in events)

    def score(self, action, events):
        landed = self.stop_tick(events)
        before = self.distance
        x = self.snap.poses[1].world[3]
        self.distance = abs((x if landed else self.landing()) - self.goal)
        hit = landed and self.distance <= self.settings.tolerance
        outcome = ("on-target" if hit else "missed") if landed else None
        return {"progress": before - self.distance, "landed": (1.0 if hit else -0.2) if landed else 0.0}, outcome

    def measures(self):
        p = self.snap.poses[1]
        return {"ball.x": p.world[3], "ball.z": p.world[11], "ball.vx": p.velocity[0], "ball.vz": p.velocity[2],
                "distance": self.distance, "target.x": self.goal}

    def reference(self):
        error = self.goal - self.landing()
        return 0 if abs(error) < 0.02 else 2 if error > 0 else 1


TASKS = {t.environment.id: t for t in (Reach, Drop)}


def task_type(parameters):
    """The class that simulates these parameters: a built-in task or a registered environment."""
    if parameters.task == "authored":
        from .authored import task_class

        return task_class(parameters)
    return TASKS[parameters.task]


def task_named(task):
    """The same for the name of a task."""
    if task in TASKS:
        return TASKS[task]
    from .authored import task_named

    return task_named(task)


def environment_of(parameters):
    """What a policy for these parameters observes and may do."""
    return task_type(parameters).environment


def make(parameters):
    """The task that owns these parameters."""
    return task_type(parameters)(parameters)


def replay(parameters, seed, actions):
    """Run recorded actions again. Returns the finished task and its state digests."""
    task = make(parameters)
    task.reset(seed)
    digests = [task.digest()]
    for action in actions:
        task.step(action)
        digests.append(task.digest())
    return task, digests
