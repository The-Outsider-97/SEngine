"""First principles: known answers of the native engine at three time steps, and what a result rests on.

Each tolerance comes from the scheme: semi-implicit Euler is of first order, so an error may be as
large as one time step allows, and halving the step must about halve it where that is the only error.
"""

import math
import unittest
from uuid import uuid4

import numpy as np

from slai_engine import _native as native
from slai_engine.domain.contracts.authored import (
    Air, Balance, Compiled, Definition, Mount, Part, ReachGoal, SceneModel, Thruster,
)
from slai_engine.domain.contracts.environment import DropParameters, ReachParameters
from slai_engine.simulation.authored import register
from slai_engine.simulation.conditions import conditions, work
from slai_engine.simulation.tasks import make
from slai_engine.training.model_registry import compare
from slai_engine.utils.engine_errors import EngineError
from test_audit import record
from test_movement import IDS, go, put, solid, task, world

G = 9.81
RATES = 60, 120, 240  # dt, dt/2 and dt/4, each with four solver steps
SUBSTEPS = 4


def crossing(values, dt):
    """Times at which a sampled value falls through zero."""
    return [dt * (i + a / (a - b)) for i, (a, b) in enumerate(zip(values, values[1:])) if a > 0 >= b]


def spun(rate, seconds, w, commands=lambda s: ()):
    """Snapshots of every tick."""
    w.start()
    s = w.snapshot()
    out = [s]
    for _ in range(round(seconds * rate)):
        s = w.step(s.stamp, 1, *commands(s))
        out.append(s)
    return out


class Principles(unittest.TestCase):
    def test_free_fall(self):
        seen = []
        for rate in RATES:
            w = world(dt=1 / rate, substeps=SUBSTEPS)
            put(w, solid(position=(0, 0, 10)))
            last = spun(rate, 1.0, w)[-1]
            step = 1 / rate / SUBSTEPS
            error = abs(last.matrices()[0].reshape(4, 4)[2, 3] - (10 - G / 2))
            self.assertLess(error, 1.001 * G * step / 2 + 1e-9)
            self.assertAlmostEqual(last.velocities()[0][2], -G, delta=1e-9)
            seen.append(error)
        for a, b in zip(seen, seen[1:]):
            self.assertAlmostEqual(a / b, 2.0, delta=0.05)

    def test_a_pendulum_has_its_period_and_keeps_its_energy(self):
        length, half, start = 0.5, 0.05, 0.3
        inertia = length**2 + (2 * half) ** 2 / 6  # of 1 kg about the hinge
        ideal = 2 * math.pi * math.sqrt(inertia / (G * length)) * (1 + start**2 / 16 + 11 * start**4 / 3072)
        for rate in RATES:
            w = world(dt=1 / rate, substeps=SUBSTEPS)
            put(w, solid(size=(half,) * 3, hinge=True, axis=(0, 1, 0), anchor=(0, 0, length), limit=3.0, angle=start))
            angles = [s.joints()[0] for s in spun(rate, 6.0, w)]
            falls = crossing([a[0] for a in angles], 1 / rate)
            period = (falls[-1] - falls[0]) / (len(falls) - 1)
            self.assertAlmostEqual(period, ideal, delta=ideal * 0.004 * 60 / rate + 1e-4)
            energy = [inertia * a[1] ** 2 / 2 + G * length * (1 - math.cos(a[0])) for a in angles]
            self.assertLess(max(abs(e / energy[0] - 1) for e in energy), 0.05 * 60 / rate)

    def test_friction_holds_and_slides(self):
        friction = 0.5
        for rate in RATES:
            for part, slides in ((0.8, False), (1.4, True)):
                w = world(dt=1 / rate, substeps=SUBSTEPS, grip=True)
                _, block = put(w, solid("floor", size=(20, 20, 0.1), mass=0.0, position=(0, 0, -0.1), friction=friction),
                               solid(position=(0, 0, 0.1), friction=friction))
                pull = native.Force(block, (part * friction * G, 0, 0))
                snaps = spun(rate, 1.5, w, lambda s: ([pull],) if s.stamp.tick >= rate // 2 else ())
                row, touch = snaps[-1].ids().index(block), w.contacts()[0]
                self.assertTrue(all(np.hypot(f[6], f[7]) <= friction * abs(f[8]) * (1 + 1e-6) + 1e-9 for f in touch))
                x, v = snaps[-1].matrices()[row].reshape(4, 4)[0, 3], snaps[-1].velocities()[row][0]
                if slides:
                    # The soft contact makes a sliding box hop by fractions of a millimetre, so its friction comes
                    # in bursts. Each burst obeys the cone, their sum is right within 3 %.
                    self.assertAlmostEqual(v, (part - 1) * friction * G, delta=0.03 * friction * G, msg=rate)
                else:
                    self.assertLess(abs(x), 0.003, rate)

    def test_a_motor_carries_what_its_limit_allows(self):
        length, need = 0.5, G * 0.5  # 1 kg held level
        for rate in RATES:
            for part, holds in ((1.3, True), (0.7, False)):
                w = world(dt=1 / rate, substeps=SUBSTEPS)
                arm, = put(w, solid(size=(0.05,) * 3, hinge=True, axis=(0, 1, 0), anchor=(-length, 0, 0), limit=1.5))
                drive = native.Drive(arm, 0.0, 400.0, 40.0, part * need)
                snaps = spun(rate, 1.0, w, lambda s: ((), (), [drive]))
                values = np.array([s.joints()[0] for s in snaps])
                self.assertLessEqual(np.abs(values[:, 2]).max(), part * need + 1e-9)
                self.assertEqual(abs(values[-1, 0]) < 0.01, holds, (rate, part, values[-1]))
                self.assertLess(np.abs(values[:, 0]).max(), 1.5 + 0.05)  # and the hinge keeps its end stop

    def test_inner_motors_cannot_move_a_free_body(self):
        """Without gravity or contact the centre of mass stays, whatever the joints of a creature do."""
        for rate in RATES:
            w = world(dt=1 / rate, substeps=SUBSTEPS, gravity=(0, 0, 0))
            root, = put(w, solid("root", mass=2.0))
            limb, = put(w, solid("limb", mass=0.5, hinge=True, axis=(0, 1, 0), parent=root, position=(0.3, 0, 0),
                                 anchor=(-0.2, 0, 0), limit=2.0))
            snaps = spun(rate, 1.0, w, lambda s: ((), (), [native.Drive(limb, math.sin(6 * s.stamp.tick / rate), 20.0, 1.0, 5.0)]))
            rows = [snaps[0].ids().index(h) for h in (root, limb)]
            centre = [np.dot((2.0, 0.5), s.matrices()[rows].reshape(-1, 4, 4)[:, :3, 3]) / 2.5 for s in snaps]
            self.assertGreater(np.ptp([s.joints()[rows[1]][0] for s in snaps]), 0.5)
            self.assertLess(np.abs(np.array(centre) - centre[0]).max(), 2e-3 * 60 / rate)

    def test_a_convex_collider_fills_a_hollow(self):
        """A known false positive: a hull has no notch, so a ball that would fall into it stays on top."""
        cup = [(x, y, z) for x in (-0.3, 0.3) for y in (-0.1, 0.1) for z in (0.0, 0.3)]  # the outline of a U with a floor of 0.1 m
        for rate in RATES:
            w = world(dt=1 / rate, substeps=SUBSTEPS)
            _, ball = put(w, solid("cup", shape="convex", hull=cup, mass=0.0),
                          solid("ball", shape="sphere", size=(0.05,) * 3, position=(0, 0, 0.45)))
            last = spun(rate, 1.5, w)[-1]
            height = last.matrices()[last.ids().index(ball)].reshape(4, 4)[2, 3]
            self.assertAlmostEqual(height, 0.35, delta=0.002)  # in the real U it would rest at 0.15

    def test_the_same_build_repeats_every_bit(self):
        for rate in RATES:
            runs = []
            for _ in range(2):
                w = world(dt=1 / rate, substeps=SUBSTEPS, grip=True)
                put(w, solid("floor", size=(5, 5, 0.1), mass=0.0), solid(position=(0, 0, 0.6), rotation=(0.4, 0.2, 0.1)))
                runs.append(b"".join(s.matrices().tobytes() for s in spun(rate, 2.0, w)))
            self.assertEqual(*runs)


class Assistance(unittest.TestCase):
    """Help from outside is named, measured and never ranked against a model without it."""

    def test_built_in_tasks_have_none(self):
        arm = conditions(ReachParameters(torque=0.5, noise=0.01))
        self.assertEqual((arm.assisted, str(arm), arm.noise, len(arm.actuators)), (False, "none", 0.01, 3))
        self.assertEqual(arm.actuators[0].most, make(ReachParameters()).TORQUE[0] / 2)
        ball = conditions(DropParameters(force=3))
        self.assertEqual((ball.actuators[0].most, ball.contact, ball.substeps), (3, "pyramidal", drop_substeps()))

    def test_help_is_named_and_measured(self):
        helped, _ = task(balance=(Balance(body=IDS["body"], torque=6.0, lift=5.0),))
        alone, _ = task(balance=())
        a, b = conditions(helped.settings), conditions(alone.settings)
        self.assertTrue(a.assisted and "6 N m" in str(a) and "5 N" in str(a))
        self.assertFalse(b.assisted)
        self.assertEqual((a.contact, a.timestep), ("elliptic", 1 / 120))
        out = []
        for now in (helped, alone):
            now.reset(3)
            go(now, 1, 8)
            out.append(work(now.settings, 3, tuple(now.actions)))
            again = make(now.settings)
            again.reset(3)
            for action in now.actions:
                again.step(action)
            self.assertEqual(again.trajectory, now.trajectory)  # measuring changed nothing
        self.assertGreater(out[0].help, 0)
        self.assertEqual(out[1].help, 0)
        self.assertTrue(all(w.motors > 0 for w in out))

    def test_a_thruster_does_work(self):
        """A push in empty space: its work is the energy that the body gains, in the axes of the world and in its own."""
        body = uuid4()
        scene = SceneModel(document=uuid4(), revision=1, sha256="0" * 64, parts=(
            Part(name="box", object=body, kind="free", position=(0, 0, 0), rotation=(0, 0, 0.7), shape="box", mass=2.0),),
            mounts=(Mount(object=body, name="Box", part=0, position=(0, 0, 0), rotation=(0, 0, 0)),))
        for own in (False, True):
            d = Definition(id=uuid4(), name="Push", document=scene.document, rate=240, gravity=0.0, tolerance=0.01,
                           goal=ReachGoal(object=body, center=(9, 9, 0), half=(0, 0, 0)),
                           thrusters=(Thruster(body=body, force=3.0, own=own, turns=("z",), torque=0.05),))
            compiled = Compiled(definition=d, scene=scene)
            now = register(compiled)(compiled.parameters())
            now.reset(3)
            go(go(now, 5, 6), 1, 20)  # turn, then push
            speed, spin = now.snap.velocities()[0], now.snap.spins()[0][:3]
            self.assertGreater(spin[2], 0.1)
            self.assertEqual(abs(speed[1]) > 0.01, own)
            found = work(now.settings, 3, tuple(now.actions))
            inertia = 2.0 * (0.2**2 + 0.2**2) / 12
            self.assertAlmostEqual(found.motors, speed @ speed + inertia * spin @ spin / 2, delta=0.03 * found.motors)
            self.assertEqual(found.help, 0)

    def test_strong_wings_are_help(self):
        for gain, assisted in ((1.0, False), (8.0, True)):
            now, _ = task(balance=(), air=Air(wings=(IDS["plate"],), gain=gain))
            found = conditions(now.settings)
            self.assertEqual((found.wing, found.assisted), (gain, assisted))

    def test_assisted_results_do_not_rank_with_others(self):
        one, two = (record(2, parameters=task(balance=b)[0].settings)
                    for b in ((), (Balance(body=IDS["body"], torque=6.0),)))
        self.assertNotEqual(one.scenario, two.scenario)
        with self.assertRaises(EngineError):
            compare(one, two)


def drop_substeps():
    return make(DropParameters()).environment.substeps


if __name__ == "__main__":
    unittest.main()
