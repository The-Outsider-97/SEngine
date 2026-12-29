"""The suggested clearance: bounding boxes against the real surfaces, one revision, and SLAI's own measurement."""

import math
import os
import unittest
from dataclasses import replace
from uuid import uuid4

import numpy as np
from slai_engine.api.contracts.requests import Distance
from slai_engine.domain.contracts.asset import Add, Transform
from slai_engine.geometry.clearance import clearance, escape, gaps, points, surrounding
from slai_engine.geometry.placement import compose
import test_documents


def box(centre, half=(0.5, 0.5, 0.5)):
    return np.array((np.subtract(centre, half), np.add(centre, half)), float)


def apart(one, two):
    """Exact distance of two convex point sets, by von Neumann's and Gilbert's descent on their difference."""
    cloud = (one[:, None] - two[None]).reshape(-1, 3)
    at = cloud[0]
    for _ in range(20000):
        towards = cloud[(cloud @ at).argmin()] - at
        gain = -at @ towards
        if gain <= 1e-13:
            break
        at = at + min(1.0, gain / (towards @ towards)) * towards
    return float(np.linalg.norm(at))


class Boxes(unittest.TestCase):
    def test_gaps_and_points_agree(self):
        rng = np.random.default_rng(3)
        for _ in range(300):
            one, two = box(rng.uniform(-2, 2, 3), rng.uniform(0.1, 1, 3)), box(rng.uniform(-2, 2, 3), rng.uniform(0.1, 1, 3))
            a, b = points(one, two)
            self.assertAlmostEqual(float(np.linalg.norm(a - b)), float(gaps(one, two[None])[0]), delta=1e-12)
            for p, home in ((a, one), (b, two)):
                self.assertTrue(((p >= home[0] - 1e-12) & (p <= home[1] + 1e-12)).all())

    def test_the_shortest_way_out_passes_everything(self):
        others = np.array((box((0, 0, 0)), box((1.3, 0, 0)), box((0, 0, -3), (5, 5, 0.5))))
        move = escape(box((0.2, 0, 0)), others, 0.1)
        self.assertAlmostEqual(np.abs(move).max(), 1.1, delta=1e-6)  # along Y or Z, X is blocked twice
        self.assertEqual(move[0], 0)
        self.assertGreaterEqual(gaps(box((0.2, 0, 0)) + move, others).min(), 0.1)
        self.assertEqual(np.abs(escape(box((9, 9, 9)), others, 0.1)).max(), 0)


@unittest.skipUnless(os.getenv("SLAI_WORKER_PYTHON"), "requires installed worker")
class Documents(unittest.TestCase):
    setUp = test_documents.DocumentsTest.setUp

    def scene(self):
        """A turned box, a ball and a box, in millimetres, far from the other objects of the model."""
        d, self.one, self.ball, self.two = self.d, uuid4(), uuid4(), uuid4()

        def at(x, y=0.0, turn=0.0):
            return tuple(map(float, compose((x, y, 90000.0), (0, 0, turn), (1, 1, 1)).flat))

        h = d.copy(d.read(self.root / "model.sgeo"), "Clear", approved=True)
        h = d.edit(h, [Add(op="add", id=self.one, name="Turned", shape="box", size=(1.0, 1.0, 1.0), transform=at(0, turn=45.0)),
                       Add(op="add", id=self.ball, name="Ball", shape="sphere", size=(1.0, 1.0, 1.0), transform=at(1500, 1500)),
                       Add(op="add", id=self.two, name="Straight", shape="box", size=(1.0, 1.0, 1.0),
                           transform=at(1100, -1100))], approved=True)
        return h, d.latest[1]

    def corners(self, asset, oid):
        s = next(s for s in asset.index.surfaces if s.id == oid)
        frame = np.reshape(s.frame, (4, 4))
        return np.unique(np.asarray(asset.meshes[oid].positions) @ frame[:3, :3].T + frame[:3, 3], axis=0)

    def test_the_boxes_are_a_lower_bound_of_the_real_gap(self):
        _, asset = self.scene()
        around = surrounding(asset)
        for a, b in ((self.one, self.ball), (self.one, self.two), (self.ball, self.two)):
            broad = float(gaps(np.array(around[a][:2]), np.array([around[b][:2]]))[0])
            real = apart(self.corners(asset, a), self.corners(asset, b))
            self.assertLessEqual(broad, real + 1e-9)
        # A side of the turned box faces the corner of the other. Its bounding box reaches further than it does.
        exact = apart(self.corners(asset, self.one), self.corners(asset, self.two))
        self.assertAlmostEqual(exact, 0.6 * math.sqrt(2) - 0.5, delta=1e-4)  # the descent ends 2e-5 above it
        broad = float(gaps(np.array(around[self.one][:2]), np.array([around[self.two][:2]]))[0])
        self.assertAlmostEqual(broad, 0.0, delta=1e-9)
        ball = around[self.ball]
        self.assertTrue((ball[0] <= np.array((1.0, 1.0, 89.5)) + 1e-9).all() and (ball[1] >= np.array((2.0, 2.0, 90.5)) - 1e-9).all())

    def test_a_suggestion_belongs_to_one_revision_and_moves_once(self):
        h, asset = self.scene()
        found = clearance(asset, self.one, {self.one}, 0.6)
        self.assertEqual((found.document, found.revision, found.sha256),
                         (asset.info.document, asset.info.revision, asset.info.sha256))
        self.assertEqual((found.object, found.unit, found.bound), (self.one, "m", True))
        self.assertIn(found.other, (self.ball, self.two))
        self.d._start()  # the worker follows the revision of the project
        ask = self.d.worker.call(Distance(op="spatial.distance", source=found.source, target=found.target))
        self.assertEqual(ask.agent, "SpatialAgent")
        low, high, _ = surrounding(asset)[self.one]
        near = min(float(gaps(np.array((low, high)), np.array([v[:2]]))[0]) for k, v in surrounding(asset).items() if k != self.one)
        self.assertAlmostEqual(ask.distance, near, delta=1e-12)
        self.assertIsNotNone(found.move)
        obj = next(o for o in asset.info.objects if o.id == self.one)
        local = np.reshape(obj.local, (4, 4)).copy()
        local[:3, 3] += np.array(found.move) * 1000  # the document is in millimetres
        self.d.edit(h, [Transform(op="transform", id=self.one, value=tuple(map(float, local.flat)))], approved=True)
        after = clearance(self.d.latest[1], self.one, {self.one}, 0.6)
        self.assertIsNone(after.move)
        self.assertGreater(after.revision, found.revision)
        self.assertGreaterEqual(float(np.linalg.norm(np.subtract(after.source, after.target))), 0.6)

    def test_what_hangs_on_an_object_moves_with_it(self):
        _, asset = self.scene()
        every = {o.id for o in asset.info.objects}
        self.assertIsNone(clearance(asset, self.one, every, 0.1))
        found = clearance(asset, self.one, {self.one, self.ball}, 0.01)
        self.assertNotEqual(found.other, self.ball)

    def test_words(self):
        _, asset = self.scene()
        found = replace(clearance(asset, self.one, {self.one}, 0.01), distance=0.25)
        self.assertEqual((found.confidence, str(found)), ("apart", "at least 0.25 m away"))
        self.assertEqual(str(replace(found, bound=False)), "about 0.25 m away")
        self.assertEqual(replace(found, distance=0.0).confidence, "unknown")


if __name__ == "__main__":
    unittest.main()
