import gc
import unittest
from slai_engine._native import Conflict, NativeError, Entity, Edit, Force
from slai_engine.simulation.scenario import drop
from slai_engine.simulation.replay import replay, seeded_actions
from slai_engine.domain.contracts.world import metres


class Physics(unittest.TestCase):
    def test_ballistics(self):
        r = drop()
        r.start()
        s = r.step(r.snapshot().stamp, 24)
        self.assertAlmostEqual(s.poses[1].world[11], 2 - 4.905 * 0.4**2, delta=0.009)
        self.assertAlmostEqual(s.poses[1].velocity[2], -9.81 * 0.4, delta=1e-10)
        self.assertAlmostEqual(
            r.ray((0, 0, 3), (0, 0, -1)).distance,
            2.9 - s.poses[1].world[11],
            delta=1e-9,
        )
        self.assertIsNone(r.ray((5, 5, 3), (0, 0, -1)))
        rest = r.step(s.stamp, 240)
        self.assertAlmostEqual(rest.poses[1].world[11], 0.1, delta=0.002)
        self.assertLess(abs(rest.poses[1].velocity[2]), 0.001)
        r.reset()
        with self.assertRaises(Conflict):
            r.step(rest.stamp)
        self.assertEqual(r.snapshot().poses[1].world[11], 2)
        del r
        gc.collect()
        self.assertEqual(s.stamp.tick, 24)
        matrix = s.poses[1].world
        matrix[11] = 99
        self.assertNotEqual(s.poses[1].world[11], 99)
        with self.assertRaises(AttributeError):
            s.stamp.tick = 9

    def test_trigger_and_replay(self):
        r = drop()
        t = Entity()
        t.instance = "sensor"
        t.trigger = True
        t.position = (0, 0, 1.3)
        t.shape = "box"
        r.apply(r.snapshot().stamp, [Edit(None, t)])
        r.start()
        events = []
        for _ in range(60):
            events.extend(e.kind for e in r.step(r.snapshot().stamp).events)
        self.assertEqual(events[:3], ["trigger.enter", "trigger.exit", "contact.enter"])
        a = seeded_actions(91, 180)
        self.assertEqual(replay(91, a), replay(91, a))
        self.assertNotEqual(replay(91, a), replay(92, seeded_actions(92, 180)))

    def test_validation(self):
        self.assertEqual(metres(1000, "mm"), 1)
        with self.assertRaises(ValueError):
            metres(1, "inch")
        r = drop()
        c = r.clone()
        r.start()
        s = r.snapshot()
        for f in [
            Force(c.snapshot().poses[1].id, (0, 0, 0)),
            Force(s.poses[1].id, (0, float("nan"), 0)),
        ]:
            with self.assertRaises(NativeError):
                r.step(s.stamp, 1, [f])
        self.assertEqual(s.stamp, r.snapshot().stamp)
        r.stop()
        for shape in ("mesh", "cone"):
            e = Entity()
            e.instance = "invalid"
            e.shape = shape
            with self.assertRaises(NativeError):
                r.apply(r.snapshot().stamp, [Edit(None, e)])

    def test_convex_and_interpolation(self):
        from slai_engine._native import interpolate

        r = drop()
        e = Entity()
        e.instance = "tetra"
        e.position = (1, 0, 1)
        e.shape = "convex"
        e.hull = [(0, 0, 0), (0.2, 0, 0), (0, 0.2, 0), (0, 0, 0.2)]
        r.apply(r.snapshot().stamp, [Edit(None, e)])
        self.assertAlmostEqual(
            r.ray((1.05, 0.05, 2), (0, 0, -1)).distance, 0.9, delta=1e-6
        )
        r.start()
        a = r.snapshot()
        b = r.step(a.stamp)
        self.assertAlmostEqual(
            interpolate(a, b, 0.5)[1][11], (2 + b.poses[1].world[11]) / 2
        )
        with self.assertRaises(Conflict):
            interpolate(b, a, 0.1)
        self.assertIn("contact.enter", [ev.kind for ev in r.step(b.stamp, 90).events])

    def test_installed_player(self):
        import json, subprocess, sys

        r = drop()
        r.start()
        expected = r.step(r.snapshot().stamp, 24).poses[1].world[11]
        result = json.loads(
            subprocess.check_output(
                [sys.executable, "-m", "slai_engine", "player", "--ticks", "24"]
            )
        )
        self.assertFalse(result["intelligence"])
        self.assertEqual(result["z"], expected)

    def test_frame(self):
        import struct
        from slai_engine._native import encode_frame

        r = drop()
        s = r.snapshot()
        data = encode_frame(s)
        del r, s
        self.assertEqual(data[:4], b"SEF\x01")
        self.assertEqual(struct.unpack_from("<Q", data, 36), (2,))
        self.assertIn(b"floor", data)
        self.assertIn(b"ball", data)

    def test_material_response(self):
        def simulate(friction, bounce):
            r = drop()
            edits = []
            for p in r.snapshot().poses:
                e = p.component
                e.restitution = bounce
                e.friction = friction
                edits.append(Edit(p.id, e))
            r.apply(r.snapshot().stamp, edits)
            r.start()
            s = r.snapshot()
            s = r.step(s.stamp, 1, [Force(s.poses[1].id, (60.0, 0, 0))])
            self.assertAlmostEqual(s.poses[1].velocity[0], 1.0, delta=1e-10)
            heights = []
            for _ in range(90):
                s = r.step(s.stamp)
                heights.append(s.poses[1].world[11])
            return max(heights[39:]), s.poses[1].velocity[0]

        smooth = simulate(0, 0)
        rough = simulate(0.9, 0)
        elastic = simulate(0.9, 0.6)
        self.assertGreater(smooth[1] - rough[1], 0.2)
        self.assertGreater(elastic[0] - rough[0], 0.05)
