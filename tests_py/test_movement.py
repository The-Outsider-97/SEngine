"""Models that move by themselves: legs, balance, moves, springs, air and wings. No worker needed."""

import math
import unittest
from uuid import uuid4

import numpy as np

from slai_engine import _native as native
from slai_engine.domain.contracts.authored import (
    Air, Balance, Compiled, Definition, Follow, JointGoal, Mount, Move, Part, Passive, ReachGoal, SceneModel, Sense,
    SurviveGoal, Thruster, Tilt,
)
from slai_engine.simulation.authored import register
from slai_engine.simulation.scene import carried

IDS = {n: uuid4() for n in ("floor", "body", "hip l", "lift l", "foot l", "hip r", "lift r", "foot r", "wing", "plate")}
WALK, OTHER = uuid4(), uuid4()


def walker():
    """A round body of 2.2 kg on two feet that swing and lift, and a wing on a hinge. Nothing holds it."""
    parts = [Part(name="floor", object=IDS["floor"], kind="static", position=(0, 0, -0.05), rotation=(0, 0, 0), shape="box",
                  half=(4, 4, 0.05), friction=0.9),
             Part(name="body", object=IDS["body"], kind="free", position=(0, 0, 0.262), rotation=(0, 0, 0), shape="sphere",
                  half=(0.2, 0.2, 0.2), mass=2.22)]
    for side, x in (("l", 0.084), ("r", -0.084)):
        hip = len(parts)
        parts += [Part(name=f"hip-{side}", object=IDS[f"hip {side}"], kind="hinge", parent=1, position=(x, 0, -0.12),
                       rotation=(0, 0, 0), axis=(-1, 0, 0), lower=-0.7, upper=0.7),
                  Part(name=f"lift-{side}", object=IDS[f"lift {side}"], kind="slide", parent=hip, position=(0, 0, 0),
                       rotation=(0, 0, 0), axis=(0, 0, 1), lower=0, upper=0.05),
                  Part(name=f"foot-{side}", object=IDS[f"foot {side}"], kind="weld", parent=hip + 1,
                       position=(0, -0.018, -0.112), rotation=(0, 0, 0), shape="box", half=(0.055, 0.075, 0.03), mass=0.066,
                       friction=0.9)]
    parts += [Part(name="wing", object=IDS["wing"], kind="hinge", parent=1, position=(0.2, 0, 0.1), rotation=(0, 0, 0),
                   axis=(0, 1, 0), lower=-1, upper=1),
              Part(name="plate", object=IDS["plate"], kind="weld", parent=8, position=(0.13, 0, 0), rotation=(0, 0, 0),
                   shape="box", half=(0.13, 0.1, 0.004), mass=0.01)]
    last = len(parts)
    parts = [p if i == 0 else p.model_copy(update={"apart": tuple(range(i + 1, last))}) for i, p in enumerate(parts)]
    at = {p.object: i for i, p in enumerate(parts)}
    mounts = tuple(Mount(object=o, name=n, part=None if n == "floor" else at[o], position=(0, 0, 0), rotation=(0, 0, 0))
                   for n, o in IDS.items())
    return SceneModel(document=uuid4(), revision=1, sha256="0" * 64, parts=tuple(parts), mounts=mounts)


SCENE = walker()
LEGS = tuple(IDS[n] for n in ("hip l", "hip r", "lift l", "lift r"))


def steps(rate, period=0.8):
    """Each foot sweeps back on the ground, then comes forward in the air. The feet take turns."""
    n, out = round(rate * period), []
    for first, late in ((2, 0.0), (5, 0.5)):
        turns = [(i / n + late) % 1 for i in range(n)]
        out.append(Follow(part=first, values=tuple(
            round(0.35 * math.cos(2 * math.pi * t) if t < 0.5 else -0.35 * math.cos(2 * math.pi * (t - 0.5)), 9) for t in turns)))
        out.append(Follow(part=first + 1, values=tuple(
            round(max(0.0, 0.03 * math.sin(2 * math.pi * (t - 0.5))), 9) if t >= 0.5 else 0.0 for t in turns)))
    return tuple(out)


def task(clips=None, **values):
    d = Definition(**{**dict(
        id=uuid4(), name="Walk", document=SCENE.document, loaded=LEGS, grip=True, rate=120, decision_ticks=12, horizon=100,
        goal=ReachGoal(object=IDS["body"], center=(0, -1.5, 0.26), half=(0.4, 0.3, 0.0), clear=0.5), tolerance=0.2, dwell=1,
        moves=(Move(name="Walk", clip=WALK), Move(name="Back", clip=WALK, speed=-1.0)),
        passive=(Passive(joint=IDS["wing"], stiffness=0.05, damping=0.002),),
        balance=(Balance(body=IDS["body"], torque=6.0),), rules=(Tilt(object=IDS["body"], limit=0.8),)), **values})
    c = Compiled(definition=d, scene=SCENE, moves=clips if clips is not None else tuple(steps(d.rate) for _ in d.moves))
    kind = register(c)
    return kind(c.parameters()), kind


def go(now, action, count):
    for _ in range(count):
        if not now.done:
            now.step(action)
    return now


def named(now):
    return dict(zip((t.name for t in now.environment.observation), now.raw))


class Walking(unittest.TestCase):
    def test_it_walks_on_its_feet(self):
        """Nothing but friction under the feet moves the creature."""
        now, kind = task()
        now.reset(1)
        go(now, 1, 50)
        x, y, z = (now.frame(1)[k][3] for k in range(3))
        self.assertLess(y, -0.4)
        self.assertLess(abs(x), 0.25)
        self.assertGreater(z, 0.22)
        slippery = kind(kind.plan.compiled.parameters(friction=0.0))
        slippery.reset(1)
        go(slippery, 1, 50)
        self.assertLess(abs(slippery.frame(1)[1][3]), 0.1)
        now.reset(1)
        go(now, 2, 50)
        self.assertGreater(now.frame(1)[1][3], 0.4)

    def test_legs_and_balance_are_needed(self):
        weak, kind = task(loaded=())  # legs only as strong as their own light feet need
        weak.reset(1)
        go(weak, 1, 30)
        self.assertLess(weak.frame(1)[2][3], 0.23)
        alone, kind = task(balance=())
        alone.reset(1)
        go(alone, 1, 60)
        self.assertEqual(alone.outcome, "fallen")
        self.assertIn("fallen", alone.environment.outcomes)

    def test_it_stands_still(self):
        now, _ = task()
        now.reset(1)
        go(now, 0, 20)
        before = now.frame(1)
        go(now, 0, 40)
        np.testing.assert_allclose(now.frame(1), before, atol=1e-5)
        self.assertGreater(before[2][3], 0.25)

    def test_the_reference_walks_to_the_target(self):
        now, _ = task(goal=ReachGoal(object=IDS["body"], center=(0, -0.7, 0.26), half=(0.0, 0.05, 0.0)), tolerance=0.2)
        now.reset(2)
        while not now.done:
            now.step(now.reference())
        self.assertEqual(now.outcome, "reached")

    def test_the_reference_turns_and_walks(self):
        """It measures what each move does on a copy, so the episode itself stays the same."""
        def legs(left, right):  # higher steps than the plain walk, because the feet drag against each other in a turn
            return tuple(f.model_copy(update={"values": tuple(round(v * way, 9) for v in f.values)})
                         for f, way in zip(steps(120, 0.6), (left, 1.6, right, 1.6)))

        moves = tuple(Move(name=n, clip=uuid4()) for n in ("Walk", "Left", "Right"))
        now, kind = task(clips=(legs(1.5, 1.5), legs(-1, 1), legs(1, -1)), moves=moves, horizon=200,
                         goal=ReachGoal(object=IDS["body"], center=(0, 0, 0.26), half=(1.0, 1.0, 0.0), clear=0.8),
                         balance=(Balance(body=IDS["body"], torque=8.0, bandwidth=16.0),))
        for seed in range(4):
            now.reset(seed)
            chosen = []
            while not now.done:
                chosen.append(now.reference())
                now.step(chosen[-1])
            self.assertLess(now.distance, 0.2, seed)
            self.assertTrue({1} < set(chosen), chosen)
            again = kind(kind.plan.compiled.parameters())
            again.reset(seed)
            for action in chosen:  # without a reference, so nothing was tried on a copy
                again.step(action)
            np.testing.assert_array_equal(again.snap.matrices(), now.snap.matrices())
        clumsy, _ = task(clips=(legs(1.5, 1.5), legs(-1, 1), legs(1, -1)), moves=moves, rules=(Tilt(object=IDS["body"], limit=0.8),))
        clumsy.reset(0)
        clumsy.reference()
        self.assertEqual(clumsy.gaits[0], (0.0, 0.0, 0.0))  # these steps are too long for a weak balance, and end in a fall
        high, _ = task(clips=(legs(1.5, 1.5), legs(-1, 1), legs(1, -1)), moves=moves,
                       goal=ReachGoal(object=IDS["body"], center=(0, 0, 0.9), half=(0.0, 0.0, 0.0)),
                       balance=(Balance(body=IDS["body"], torque=8.0, bandwidth=16.0),))
        high.reset(0)
        self.assertIsNone(high.steer())  # the target is right above, so looking ahead has to choose

    def test_an_episode_repeats(self):
        now, kind = task(air=Air(wind=(1.0, 0.0, 0.0), wings=(IDS["plate"],)), senses=(
            Sense(object=IDS["body"], kind="spin"), Sense(object=IDS["foot l"], kind="contact")))
        actions = [1, 1, 1, 0, 2, 2, 1, 1, 0, 1]
        trails = []
        for other in (now, kind(now.settings)):
            other.reset(5)
            for k, a in enumerate(actions):
                if k == 6:
                    twin = other.branch()
                other.step(a)
            for a in actions[6:]:
                twin.step(a)
            trails += [other.trajectory, twin.trajectory]
        self.assertEqual(len(set(trails)), 1)


class Moves(unittest.TestCase):
    def test_moves_fade_and_share_their_clip(self):
        now = kicking()
        now.reset(1)
        go(now, 3, 5)  # half a second at a fixed pose
        self.assertAlmostEqual(now.table[now.row[2]][0], 0.5, delta=0.05)
        now.active = None
        targets = []
        for _ in range(12):
            now.go_on()
            targets.append(next(d.target for d in now.clip(0) if d.body == now.handles[2]))
        self.assertTrue(all(a > b for a, b in zip(targets, targets[1:])))  # comes back smoothly
        self.assertLess(max(a - b for a, b in zip(targets, targets[1:])), 0.05)

    def test_forward_and_back_meet(self):
        now, _ = task()
        now.reset(1)
        go(now, 1, 3)
        self.assertAlmostEqual(now.phase[0], 36)
        go(now, 2, 3)
        self.assertAlmostEqual(now.phase[0], 0)
        self.assertEqual([a.name for a in now.environment.actions], ["hold", "move.walk", "move.back"])
        self.assertEqual([a.label for a in now.environment.actions], ["Hold", "Walk", "Back"])

    def test_refusals(self):
        with self.assertRaises(ValueError):
            Move(name="Still", clip=WALK, speed=0.0)
        with self.assertRaises(ValueError):
            task(clips=((), ()))
        with self.assertRaises(ValueError):  # the wing hangs on a spring already
            task(clips=((Follow(part=8, values=(0.0,)),),) * 2)
        with self.assertRaises(ValueError):
            task(air=Air(wings=(IDS["body"],)))  # a sphere is no wing
        with self.assertRaises(ValueError):
            Thruster(body=IDS["body"], force=1.0, axes=(), turns=("z",))
        with self.assertRaises(ValueError):
            task(loaded=(IDS["body"],))


def kicking():
    """The two walks and a third move that holds the left hip at half a radian."""
    d = task()[1].plan.compiled.definition
    d = Definition.model_validate({**d.__dict__, "moves": (*d.moves, Move(name="Kick", clip=OTHER, blend=0.1))})
    c = Compiled(definition=d, scene=SCENE, moves=(steps(120), steps(120), (Follow(part=2, values=(0.5,)),)))
    return register(c)(c.parameters())


class Senses(unittest.TestCase):
    def test_senses_follow_the_body(self):
        kinds = ("tilt", "spin", "velocity", "bearing")
        now, _ = task(moves=(), rules=(), balance=(), loaded=(), gravity=0.0,
                      thrusters=(Thruster(body=IDS["body"], force=5.0, axes=("x",), turns=("x", "z"), torque=0.05, own=True),),
                      senses=tuple(Sense(object=IDS["body"], kind=k) for k in kinds))
        names = [a.name for a in now.environment.actions]
        self.assertEqual(names, ["hold", "body.x-up", "body.x-down", "body.turn-x-up", "body.turn-x-down",
                                 "body.turn-z-up", "body.turn-z-down"])
        now.reset(1)
        now.sense()
        go(now, names.index("body.turn-z-up"), 6)
        go(now, 0, 12)
        s = named(now)
        self.assertGreater(s["body.spin-z"], 0.1)
        self.assertAlmostEqual(s["body.tilt-x"], 0, delta=0.05)
        m = now.frame(1)
        yaw = math.atan2(m[1][0], m[0][0])
        away = np.subtract(now.target, [m[k][3] for k in range(3)])[:2]
        flat = away @ np.array(((math.cos(yaw), -math.sin(yaw)), (math.sin(yaw), math.cos(yaw)))) / np.linalg.norm(away)
        np.testing.assert_allclose((s["body.bearing-x"], s["body.bearing-y"]), flat, atol=0.02)
        go(now, names.index("body.x-up"), 1)  # forward for the body, wherever it points
        self.assertGreater(named(now)["body.velocity-x"], 0.1)
        now.reset(1)
        go(now, names.index("body.turn-x-up"), 6)
        go(now, 0, 6)
        self.assertGreater(named(now)["body.tilt-y"] ** 2, 0.001)

    def test_touch(self):
        now, _ = task(senses=(Sense(object=IDS["foot l"], kind="contact"), Sense(object=IDS["plate"], kind="contact")))
        now.reset(1)
        go(now, 0, 10)
        s = named(now)
        self.assertEqual((s["foot-l.contact"], s["plate.contact"]), (1.0, 0.0))
        felt = set()
        for _ in range(16):
            now.step(1)
            felt.add(named(now)["foot-l.contact"])
        self.assertEqual(felt, {0.0, 1.0})  # it steps


class Flying(unittest.TestCase):
    def test_lift_carries_the_weight_and_no_more(self):
        for lift, falls in ((100.0, False), (10.0, True)):
            now, _ = task(moves=(), rules=(Tilt(object=IDS["body"], limit=2.0),), goal=SurviveGoal(), horizon=10, loaded=(),
                          balance=(Balance(body=IDS["body"], torque=6.0, lift=lift),),
                          thrusters=(Thruster(body=IDS["body"], force=5.0, axes=("z",)),))
            now.reset(1)
            go(now, 1, 5)  # up
            go(now, 0, 5)
            self.assertEqual(now.snap.velocities()[now.row[1]][2] < 0.05, falls)

    def test_a_push_is_righted(self):
        now, _ = task(moves=(), balance=(Balance(body=IDS["body"], torque=6.0, lift=100.0, heading=True),), rules=(),
                      loaded=(), thrusters=(Thruster(body=IDS["body"], force=5.0, axes=(), turns=("x", "z"), torque=2.0),))
        now.reset(1)
        go(now, 1, 3)
        go(now, 3, 3)
        self.assertGreater(now.lean(now.turned(1)), 0.02)
        go(now, 0, 30)
        turned = now.turned(1)
        self.assertLess(now.lean(turned), 0.02)
        self.assertLess(abs(math.atan2(turned[1][0], turned[0][0])), 0.02)


def world(**values):
    config = native.Config()
    for name, value in values.items():
        setattr(config, name, value)
    return native.Runtime(config)


def solid(name="b", shape="box", size=(0.1, 0.1, 0.1), mass=1.0, **values):
    out = native.Entity()
    out.instance, out.shape, out.size, out.mass = name, shape, size, mass
    for key, value in values.items():
        setattr(out, key, value)
    return out


def put(w, *entities):
    return w.apply(w.snapshot().stamp, [native.Edit(None, e) for e in entities])


class Native(unittest.TestCase):
    def test_firm_contacts_hold_on_a_slope(self):
        slid = []
        for grip in (False, True):
            w = world(grip=grip)
            slope = math.radians(25)  # steeper than most ramps, less than the friction angle of 38.7 degrees
            block = put(w, solid("ramp", size=(3, 3, 0.1), mass=0.0, rotation=(0, slope, 0)),
                        solid(position=(0.2 * math.sin(slope), 0, 0.2 * math.cos(slope)), rotation=(0, slope, 0)))[1]
            w.start()
            s = w.step(w.snapshot().stamp, 30)
            row = s.ids().index(block)
            start = s.matrices()[row].reshape(4, 4)[:3, 3]
            s = w.step(s.stamp, 600)
            slid.append(float(np.linalg.norm(s.matrices()[row].reshape(4, 4)[:3, 3] - start)))
        self.assertLess(slid[1], 0.002)
        self.assertLess(slid[1], slid[0] / 3)

    def test_a_plate_in_the_wind(self):
        """Lift and drag of a thin plate at an angle, against the closed form that the engine states."""
        for degrees in (0, 5, 15, 40):
            w = world(gravity=(0, 0, 0), density=1.204, wind=(5.0, 0, 0), dt=1 / 120)
            angle = math.radians(degrees)
            put(w, solid(size=(0.15, 0.3, 0.004), mass=100.0, wing=1.0, rotation=(0, angle, 0)))
            w.start()
            s = w.step(w.snapshot().stamp, 12)
            force = np.array(s.velocities()[0]) * 100.0 / 0.1
            unit = 0.5 * 1.204 * 25 * 0.18
            normal = 2 * math.sin(angle)
            drag = normal * math.sin(angle) + 0.02 * math.cos(angle) ** 2
            lift = normal * math.cos(angle) - 0.02 * math.sin(angle) * math.cos(angle)
            self.assertAlmostEqual(force[0] / unit, drag, delta=0.01 + 0.01 * drag)
            self.assertAlmostEqual(abs(force[2]) / unit, abs(lift), delta=0.01 + 0.01 * abs(lift))

    def test_wind_carries_and_air_slows(self):
        w = world(density=1.204, viscosity=1.8e-5, dt=1 / 120)
        put(w, solid(shape="sphere", mass=0.05))
        w.start()
        s = w.step(w.snapshot().stamp, 2400)
        first = -s.velocities()[0][2]
        s = w.step(s.stamp, 600)
        self.assertAlmostEqual(-s.velocities()[0][2], first, delta=0.01)  # terminal speed
        self.assertTrue(3 < first < 9)  # 7.2 m/s for a drag coefficient of 0.5

    def test_torque_and_own_axes(self):
        for own in (False, True):
            w = world(gravity=(0, 0, 0))
            box, = put(w, solid(rotation=(0, 0, math.pi / 2)))
            w.start()
            s = w.step(w.snapshot().stamp, 6, [native.Force(box, (1.0, 0, 0), (0, 0, 0.001), own)])
            v = s.velocities()[0]
            self.assertAlmostEqual(v[1 if own else 0], 0.1, delta=1e-3)
            # 1 kg cube of 0.2 m: inertia m a^2 / 6
            self.assertAlmostEqual(s.spins()[0][2], 0.001 * 0.1 / (0.04 / 6), delta=1e-5)

    def test_a_spring_and_a_gear(self):
        for gear in (0.0, 1.0):
            w = world(gravity=(0, 0, 0), dt=1 / 240, substeps=8)
            put(w, solid("b", slide=True, axis=(1, 0, 0), stiffness=100.0, armature=gear, angle=0.1, limit=1.0))
            w.start()
            s, seen = w.snapshot(), []
            for _ in range(480):
                s = w.step(s.stamp, 1)
                seen.append(s.joints()[0][0])
            turns = [i for i, (a, b) in enumerate(zip(seen, seen[1:])) if a > 0 >= b]
            period = (turns[-1] - turns[0]) / (len(turns) - 1) / 240
            self.assertAlmostEqual(period, 2 * math.pi * math.sqrt((1 + gear) / 100), delta=0.01)

    def test_a_joint_may_carry_only_joints(self):
        w = world()
        frame = solid("first", hinge=True, axis=(0, 1, 0))
        a, = put(w, frame)
        second = solid("second", slide=True, axis=(0, 0, 1), parent=a)
        put(w, second)
        frame.shape, frame.mass = "none", 0.0
        w.apply(w.snapshot().stamp, [native.Edit(a, frame)])
        w.start()
        self.assertEqual(w.step(w.snapshot().stamp, 10).stamp.tick, 10)

    def test_refusals(self):
        for values in (dict(shape="sphere", wing=1.0), dict(stiffness=1.0), dict(mass=0.0, wing=1.0)):
            with self.assertRaises(native.NativeError):
                put(world(), solid(**values))
        for values in (dict(density=-1.0), dict(wind=(1e3, 0, 0))):
            with self.assertRaises(native.NativeError):
                world(**values)


class Old(unittest.TestCase):
    def test_earlier_definitions_keep_their_identity(self):
        """New fields that are not in use do not appear in what is stored and hashed."""
        d = Definition(id=uuid4(), name="Old", document=SCENE.document, goal=JointGoal(joint=IDS["wing"], lower=0.1, upper=0.5),
                       thrusters=(Thruster(body=IDS["body"], force=1.0),))
        stored = d.model_dump()
        self.assertFalse({"moves", "passive", "loaded", "balance", "air", "grip", "senses"} & set(stored))
        self.assertEqual(set(stored["thrusters"][0]), {"body", "force", "axes"})
        self.assertNotIn("moves", Compiled(definition=d, scene=SCENE).model_dump())
        self.assertAlmostEqual(carried(SCENE.parts, 3), 2.362, delta=1e-9)


if __name__ == "__main__":
    unittest.main()
