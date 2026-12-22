"""Recorded runs of real compiled documents on the native runtime."""

import os
import unittest
from uuid import uuid4

import numpy as np
from slai_engine.domain.contracts.asset import (
    Add, Animate, Body, Collider, Component, SetComponent,
)
from slai_engine.domain.contracts.rig import Clip, Joint, Keyframe, Rig, Track
from slai_engine.domain.contracts.simulation import RunSettings
from slai_engine.utils.engine_errors import EngineError

from slai_engine.simulation.run import Run
import test_documents


def at(x, y, z):
    m = np.eye(4)
    m[:3, 3] = x, y, z
    return tuple(map(float, m.flat))


@unittest.skipUnless(os.getenv("SLAI_WORKER_PYTHON"), "requires installed worker")
class Simulation(unittest.TestCase):
    setUp = test_documents.DocumentsTest.setUp

    def scene(self, *extra):
        d = self.d
        h = d.copy(d.read(self.root / "model.sgeo"), "Sim", approved=True)
        self.floor, self.crate, self.lid = uuid4(), uuid4(), uuid4()
        solid = Component(collider=Collider(type="box"))
        h = d.edit(h, [
            Add(op="add", id=self.floor, name="Floor", shape="box", size=(20.0, 20.0, 1.0),
                transform=at(0, 0, -10500), component=solid),
            Add(op="add", id=self.crate, name="Crate", shape="box", size=(0.6, 0.4, 0.4),
                transform=at(0, 0, -9700),
                component=Component(body=Body(mass=2.0, friction=0.5))),
            Add(op="add", id=self.lid, name="Lid", shape="box", size=(0.1, 0.1, 0.1),
                parent=self.crate, transform=at(0, 0, 250)),
            *extra], approved=True)
        return h, d.latest[1]

    def test_rigid_body(self):
        h, asset = self.scene()
        stored = self.p.resolve(h)
        settings = RunSettings(duration=2.0)
        run = Run(asset, settings)
        self.assertEqual(run.advance(1000), 120)
        self.assertTrue(run.finished)
        n = run.order.index(self.crate)
        first, last = run.matrices(0), run.matrices(run.tick)
        self.assertAlmostEqual(first[n][2, 3], -9.7)
        self.assertAlmostEqual(last[n][2, 3], -9.8, places=2)
        self.assertGreater(np.linalg.norm(last[n][:2, 3]), 0.02)
        lid = run.order.index(self.lid)
        np.testing.assert_allclose(np.linalg.inv(last[n]) @ last[lid],
                                   np.linalg.inv(first[n]) @ first[lid], atol=1e-9)
        still = [i for i, c in enumerate(run.carrier) if c < 0]
        np.testing.assert_array_equal(first[still], last[still])
        self.assertIn("contact.enter", [e[1] for e in run.events])
        self.assertGreater(run.stats[-1].contacts, 0)
        self.assertGreater(run.stats[-1].step_ns, 0)
        digest, frames = run.digest(), len(run.frames)
        run.reset()
        self.assertEqual((run.tick, run.events), (0, []))
        run.advance(50)
        run.advance(1000)
        self.assertEqual((run.digest(), len(run.frames)), (digest, frames))
        other = Run(asset, settings.model_copy(update={"seed": 7}))
        other.advance(1000)
        self.assertNotEqual(other.digest(), digest)
        falling = Run(asset, settings.model_copy(update={"gravity": 0.0, "rate": 240}))
        falling.advance(1)
        self.assertAlmostEqual(falling.stats[1].kinetic, 0, places=2)
        self.assertEqual(self.p.resolve(h), stored)

    def test_rig_motion(self):
        arm = uuid4()
        h, asset = self.scene(
            Add(op="add", id=arm, name="Pusher", shape="box", size=(0.2, 1.0, 0.3),
                transform=at(-800, 0, -9800),
                component=Component(collider=Collider(type="box"))))
        with self.assertRaises(EngineError) as err:
            Run(asset, RunSettings(scenario="rig-motion"))
        self.assertEqual(err.exception.reason, "run_clip")
        clip = Clip(id=uuid4(), name="Push", duration=2.0, tracks=(Track(
            object=arm, property="joint",
            keys=(Keyframe(time=0.0, value=(0.0,)), Keyframe(time=2.0, value=(800.0,)))),))
        rig = Rig(joints=(Joint(object=arm, kind="prismatic", axis=(1.0, 0.0, 0.0), upper=900.0),),
                  clips=(clip,), active=clip.id)
        self.d.edit(h, [Animate(op="animate", value=rig)], approved=True)
        run = Run(self.d.latest[1], RunSettings(scenario="rig-motion", duration=3.0))
        run.advance(1000)
        pose = run.matrices(run.tick)
        self.assertAlmostEqual(pose[run.order.index(arm)][0, 3], 0, places=9)
        self.assertGreater(pose[run.order.index(self.crate)][0, 3], 0.38)
        self.assertEqual(run.parts[[p.object for p in run.parts].index(arm)].kinematic, True)

    def test_colliders(self):
        for kind in ("sphere", "convex", "box"):
            h, asset = self.scene(
                Add(op="add", id=uuid4(), name="Ball", shape="cylinder", size=(0.4, 0.4, 0.4),
                    transform=at(3000, 0, -9000), component=Component(
                        body=Body(mass=1.0), collider=Collider(type=kind))))
            with self.subTest(kind=kind):
                run = Run(asset, RunSettings(duration=2.0))
                run.advance(1000)
                ball = next(o.id for o in asset.info.objects if o.name == "Ball")
                self.assertAlmostEqual(run.matrices(run.tick)[run.order.index(ball)][2, 3], -9.8,
                                       places=1)

    def test_refusals(self):
        d = self.d
        h, _ = self.scene()
        solid = Component(collider=Collider(type="box"))
        for change, reason in (
            (SetComponent(op="component", id=self.lid, value=solid), "body_nested"),
            (SetComponent(op="component", id=self.crate,
                          value=Component(body=Body(), collider=Collider(type="none"))), "body_shape"),
        ):
            h = d.edit(h, [change], approved=True)
            with self.subTest(reason=reason), self.assertRaises(EngineError) as err:
                Run(d.latest[1], RunSettings())
            self.assertEqual(err.exception.reason, reason)
            h = d.undo(approved=True)
        bare = d.inspect_file("model.sgeo", adopt=True)
        with self.assertRaises(EngineError) as err:
            Run(d.compile(bare)[0], RunSettings())
        self.assertEqual(err.exception.reason, "run_bodies")
