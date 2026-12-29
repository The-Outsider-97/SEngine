"""Recorded runs of real compiled documents on the native runtime."""

import csv
import json
import os
import queue
import threading
import time
import tracemalloc
import unittest
from hashlib import sha256
from pathlib import Path
from unittest import mock
from uuid import uuid4

import numpy as np
from slai_engine.domain.contracts.asset import (
    Add, Animate, Body, Collider, Component, SetComponent,
)
from slai_engine.domain.contracts.rig import Clip, Joint, Keyframe, Rig, Track
from slai_engine.domain.contracts.simulation import RunSettings
from slai_engine.utils.engine_errors import EngineError

from slai_engine.assets import library
from slai_engine.rigging.animation import Player, clip_of
from slai_engine.simulation import report
from slai_engine.simulation.acting import Acting, actions, creature, resolved
from slai_engine.simulation.articulated import run_of
from slai_engine.simulation.live import READ, LiveRun
from slai_engine.simulation.run import Run
from slai_engine.simulation.solids import RAYS, directions, hull
import test_documents


def at(x, y, z):
    m = np.eye(4)
    m[:3, 3] = x, y, z
    return tuple(map(float, m.flat))


class Around:
    """A real run with one method replaced."""

    def __init__(self, run):
        self.run = run

    def __getattr__(self, name):
        return getattr(self.run, name)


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

    def test_the_automatic_run_takes_what_the_tests_refuse(self):
        """Solids carried by a moving body, no joints, no clip: one kind of run for every scene."""
        h, asset = self.scene()
        self.assertEqual([v for _, v in actions(asset.info)], ["push", "hold"])
        self.assertIsNone(creature(asset.info))
        solid = Component(collider=Collider(type="box"))
        self.d.edit(h, [SetComponent(op="component", id=self.lid, value=solid)], approved=True)
        asset = self.d.latest[1]
        with self.assertRaises(EngineError):
            Run(asset, RunSettings())
        moved = {}
        for action in ("push", "hold"):
            run = run_of(asset, RunSettings(scenario="auto", action=action, duration=2.0))
            self.assertIsInstance(run, Acting)
            run.advance(1000)
            first, last = (run.matrices(t)[run.order.index(self.crate)] for t in (0, run.tick))
            moved[action] = float(np.linalg.norm((last - first)[:2, 3]))
            lid = run.order.index(self.lid)
            np.testing.assert_allclose(np.linalg.inv(last) @ run.matrices(run.tick)[lid],
                                       np.linalg.inv(first) @ run.matrices(0)[lid], atol=1e-6)
        self.assertGreater(moved["push"], 0.02)
        self.assertLess(moved["hold"], 0.005)
        bare = SetComponent(op="component", id=self.crate, value=None)
        self.d.edit(self.d.latest[0], [bare, SetComponent(op="component", id=self.lid, value=None)], approved=True)
        with self.assertRaises(EngineError) as err:
            run_of(self.d.latest[1], RunSettings(scenario="auto"))
        self.assertEqual(err.exception.reason, "run_still")

    def strider(self):
        """A free body on two legs, high above its feet, and a clip that swings the legs."""
        body, hips, legs = uuid4(), (uuid4(), uuid4()), (uuid4(), uuid4())
        solid = Component(collider=Collider(type="box"))
        made = [Add(op="add", id=body, name="Body", shape="box", size=(0.3, 0.2, 0.2), transform=at(2000, 0, -9395),
                    component=Component(body=Body(mass=2.0, friction=0.9), collider=Collider(type="box")))]
        for hip, leg, x in zip(hips, legs, (-100, 100)):
            made += [Add(op="add", id=hip, name="Hip", parent=body, shape="group", transform=at(x, 0, -100)),
                     Add(op="add", id=leg, name="Leg", parent=hip, shape="box", size=(0.06, 0.06, 0.4),
                         transform=at(0, 0, -200), component=solid)]
        h, _ = self.scene(*made)
        clip = Clip(id=uuid4(), name="Swing", duration=0.5, tracks=tuple(Track(object=hip, property="joint", keys=tuple(
            Keyframe(time=t, value=(sign * v,)) for t, v in ((0.0, 0.0), (0.125, 0.15), (0.375, -0.15), (0.5, 0.0))))
            for hip, sign in zip(hips, (1, -1))))
        rig = Rig(joints=tuple(Joint(object=hip, kind="revolute", axis=(1.0, 0.0, 0.0), lower=-0.8, upper=0.8)
                               for hip in hips), clips=(clip,), active=clip.id)
        self.d.edit(h, [Animate(op="animate", value=rig)], approved=True)
        return self.d.latest[1], body, clip

    def test_a_creature_acts(self):
        """The clip repeats, help keeps the model upright or carries it, and without help it can fall."""
        asset, body, clip = self.strider()
        self.assertEqual(creature(asset.info).id, body)
        self.assertEqual([v for _, v in actions(asset.info)], [clip.id.hex, "hold", "loose", "push"])
        default = resolved(asset.info, RunSettings(scenario="auto"))
        self.assertEqual((default.action, default.support, default.density), (clip.id.hex, "upright", 1000.0))
        still = clip.model_copy(update=dict(id=uuid4(), name="Rest", tracks=tuple(t.model_copy(update=dict(
            keys=tuple(k.model_copy(update=dict(value=(k.value[0] / 10,))) for k in t.keys))) for t in clip.tracks)))
        shown = asset.info.model_copy(update=dict(rig=asset.info.rig.model_copy(update=dict(
            clips=(still, clip), active=still.id))))
        self.assertEqual(actions(shown)[0][1], still.id.hex)
        self.assertEqual(resolved(shown, RunSettings(scenario="auto")).action, clip.id.hex, "a run shows something")
        gone = resolved(asset.info, RunSettings(scenario="auto", action="0" * 32))
        self.assertEqual(gone.action, clip.id.hex, "a clip that was deleted is not asked for")
        self.assertEqual(resolved(asset.info, RunSettings()), RunSettings(), "a special test stays as it is")

        def go(**values):
            run = run_of(asset, RunSettings(scenario="auto", duration=4.0, **values))
            run.advance(1000)
            n = run.order.index(body)
            return run, [run.matrices(t)[n] for t in range(run.tick + 1)]

        run, poses = go()
        self.assertGreater(min(p[2, 2] for p in poses), 0.9)
        hip = run.parts[run.joints[0]].object
        late = [run.joint(t, hip)[0] for t in range(180, 240)]
        self.assertGreater(np.ptp(late), 0.1, "the clip goes on after its end")
        again = run.digest()
        self.assertEqual(go()[0].digest(), again)
        _, limp = go(action="loose")
        self.assertLess(limp[-1][2, 3], limp[0][2, 3] - 0.05)
        _, carried = go(action="hold", support="carry")
        self.assertGreater(carried[-1][2, 3], carried[0][2, 3] - 0.05)
        _, alone = go(action="push", support="none")
        self.assertLess(min(p[2, 2] for p in alone), 0.7, "nothing holds a creature that is pushed")
        self.assertEqual(resolved(asset.info, RunSettings(scenario="auto", action="push")).support, "none")
        with self.assertRaises(ValueError):
            RunSettings(action="fly")

    def test_limits(self):
        """F10 and F12: what a run and a hull may use does not grow with the scene or the mesh."""
        _, asset = self.scene()
        run = Run(asset, RunSettings(duration=1.0))
        with mock.patch("slai_engine.simulation.run.EVENT_LIMIT", 1):
            run.advance(60)
        self.assertEqual((len(run.events), run.missed > 0), (1, True))
        trail = sha256()
        for frame, (_, pairs) in zip(run.frames, run.points):
            self.assertLessEqual(len(pairs), run.recorded)
            trail.update(frame.tobytes())
        self.assertNotEqual(run.digest(), trail.hexdigest(), "contacts belong to the fingerprint as well")
        with self.assertRaises(ValueError):
            run.frames[0][0, 0, 0] = 1.0  # a published tick never changes
        with mock.patch("slai_engine.simulation.run.RECORD_LIMIT", 1 << 16), self.assertRaises(EngineError) as err:
            Run(asset, RunSettings(duration=100.0))
        self.assertEqual(err.exception.reason, "run_length")
        points = np.random.default_rng(0).standard_normal((300_000, 3))
        points /= np.linalg.norm(points, axis=1)[:, None]
        tracemalloc.start()
        found = hull(points)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        self.assertLess(peak, 120 << 20)  # all products at once would need 590 MB
        rays = directions(RAYS)
        np.testing.assert_array_equal(found, np.unique(found, axis=0))
        # The support in every tested direction is the one of the whole mesh.
        np.testing.assert_allclose((found @ rays.T).max(0), np.max([(p @ rays.T).max(0) for p in np.array_split(
            points, 50)], axis=0), atol=1e-12)

    def test_owner_thread(self):
        """F09: the native world lives on its own thread, and the caller never waits for ticks it did not ask for."""
        _, asset = self.scene()
        ready = queue.Queue()
        live = LiveRun(asset, RunSettings(duration=2.0), lambda *a: ready.put(a))
        self.addCleanup(live.close)
        self.assertEqual(ready.get(timeout=20), (live, None))
        self.assertNotEqual(live.thread.ident, threading.get_ident())
        live.want(40)
        end = time.monotonic() + 10
        while live.tick < 40 and time.monotonic() < end:
            time.sleep(0.005)
        self.assertEqual(live.hold(), 40)
        for name in READ - {"busy"}:  # what the panels show comes through here
            self.assertIsNotNone(getattr(live, name), name)
        self.assertFalse(live.conditions.assisted)
        self.assertEqual(live.advance(1000), 80)
        whole = Run(asset, RunSettings(duration=2.0))
        whole.advance(1000)
        self.assertEqual(live.digest(), whole.digest())
        with self.assertRaises(AttributeError):
            live.world  # the native world is not for other threads
        live.reset()
        self.assertEqual(live.tick, 0)
        live.close()
        self.assertTrue(live.join(10))
        with self.assertRaises(EngineError):
            live.advance()
        failed = LiveRun(asset, RunSettings(scenario="rig-motion"), lambda *a: ready.put(a))
        self.assertEqual(ready.get(timeout=20)[1].reason, "run_clip")
        self.assertTrue(failed.join(10))

    # E03: however the owner thread ends, everybody gets an answer and the native world is closed.

    def live(self, ready=None, around=None, **settings):
        """A live run of the real scene. `around` wraps the real native run to inject one fault."""
        asset = self.scene()[1]
        made = []

        def build(*args):
            run = run_of(*args)
            made.append(run if around is None else around(run))
            return made[-1]

        patch = mock.patch("slai_engine.simulation.live.run_of", build)
        patch.start()
        self.addCleanup(patch.stop)
        told = queue.Queue()
        live = LiveRun(asset, RunSettings(duration=2.0, **settings), ready or (lambda *a: told.put(a)))
        self.addCleanup(live.join, 10)
        self.addCleanup(live.close)
        return live, told, made

    def refused(self, code, work, *args, reason=None, **values):
        with self.assertRaises(EngineError) as caught:
            work(*args, **values)
        self.assertEqual((caught.exception.code, caught.exception.reason), (code, reason))

    def test_close_before_ready(self):
        entered, go, closed = threading.Event(), threading.Event(), []

        class Slow(Around):
            def close(self):
                closed.append(threading.get_ident())
                self.run.close()

        def around(run):
            entered.set()
            go.wait(10)
            return Slow(run)

        live, told, _ = self.live(around=around)
        self.assertTrue(entered.wait(20))
        self.refused("conflict", live.hold, reason="run_unavailable")
        live.close()
        live.close()
        self.refused("cancel", live.advance)
        go.set()
        self.assertTrue(live.join(10))
        self.assertEqual(closed, [live.thread.ident])  # once, on the thread that built it

    def test_a_ready_callback_that_raises(self):
        closed = threading.Event()

        class Seen(Around):
            def close(self):
                self.run.close()
                closed.set()

        def ready(live, error):
            raise RuntimeError("the window is gone")

        with self.assertLogs("sengine.simulation", "ERROR"):
            live, _, _ = self.live(ready, Seen)
            self.assertTrue(live.join(20))
        self.assertTrue(closed.is_set())
        self.assertIsInstance(live.error, RuntimeError)
        self.refused("conflict", live.hold, reason="run_unavailable")
        live.close()
        self.refused("cancel", live.hold)

    def test_a_request_from_the_ready_callback(self):
        """It would wait for its own thread, so it is refused instead of hanging."""
        seen = queue.Queue()

        def ready(live, error):
            try:
                live.hold()
            except EngineError as exc:
                seen.put(exc.reason)

        live, _, _ = self.live(ready)
        self.assertEqual(seen.get(timeout=20), "run_unavailable")
        self.assertEqual(live.advance(3), 3)

    def test_the_owner_ends_with_requests_in_line(self):
        entered, go = threading.Event(), threading.Event()

        class Fatal(Around):
            def advance(self, count):
                entered.set()
                go.wait(10)
                raise SystemExit("the native library gave up")

            def close(self):
                self.run.close()
                raise RuntimeError("and does not close either")

        live, told, _ = self.live(around=Fatal)
        told.get(timeout=20)
        errors = queue.Queue()

        def ask(work):
            try:
                work()
            except BaseException as exc:
                errors.put(exc)

        first = threading.Thread(target=ask, args=(live.advance,))
        first.start()
        self.assertTrue(entered.wait(10))
        rest = [threading.Thread(target=ask, args=(w,)) for w in (live.hold, live.reset, live.advance)]
        for t in rest:
            t.start()
        self.until(lambda: len(live._orders) == 3)
        with live._wake:
            live._orders.insert(0, ())  # what the loop cannot read, so the loop itself fails
        with self.assertLogs("sengine.simulation", "ERROR"):
            go.set()
            for t in (first, *rest):
                t.join(10)
                self.assertFalse(t.is_alive())
            self.assertTrue(live.join(10))
        found = [errors.get_nowait() for _ in range(4)]
        self.assertEqual(sorted(type(e).__name__ for e in found), ["EngineError"] * 3 + ["SystemExit"])
        self.assertEqual({e.reason for e in found if isinstance(e, EngineError)}, {"run_unavailable"})
        self.refused("conflict", live.hold, reason="run_unavailable")

    def until(self, state, seconds=10):
        end = time.monotonic() + seconds
        while not state():
            self.assertLess(time.monotonic(), end, "never happened")
            time.sleep(0.002)

    def test_a_native_step_that_stalls(self):
        """The caller gets its answer at the deadline or at close. The step ends on its own thread."""
        entered, go = threading.Event(), threading.Event()

        class Stalls(Around):
            def advance(self, count):
                entered.set()
                go.wait(20)
                return self.run.advance(count)

        self.addCleanup(go.set)
        live, told, made = self.live(around=Stalls)
        told.get(timeout=20)
        live.want(4)
        self.assertTrue(entered.wait(10))
        start = time.monotonic()
        self.refused("timeout", live.hold, 0.2, reason="run_timeout")
        self.refused("timeout", live.reset, 0.2, reason="run_timeout")
        self.assertLess(time.monotonic() - start, 2)
        self.assertEqual(live._orders, [])  # a request without a caller is not carried out later
        go.set()
        self.until(lambda: made[0].run.tick == 4)
        self.assertEqual(live.hold(), 4)  # so the run was not reset, and it did not go on
        go.clear()
        entered.clear()
        answers = queue.Queue()

        def ask():
            try:
                answers.put(live.advance(4))
            except EngineError as exc:
                answers.put(exc.code)

        waiting = threading.Thread(target=ask)
        waiting.start()
        self.assertTrue(entered.wait(10))
        live.close()
        self.assertEqual(answers.get(timeout=2), "cancel")  # while the step still runs
        self.assertTrue(live.thread.is_alive())
        go.set()
        waiting.join(10)
        self.assertTrue(live.join(10))

    def test_requests_and_close_at_the_same_time(self):
        asset, told = self.scene()[1], queue.Queue()
        for turn in range(8):
            live = LiveRun(asset, RunSettings(duration=2.0), lambda *a: told.put(a))
            self.addCleanup(live.close)
            told.get(timeout=20)
            gate, answers = threading.Barrier(7), queue.Queue()

            def ask(work):
                gate.wait(10)
                for _ in range(20):
                    try:
                        work()
                        answers.put("done")
                    except EngineError as exc:
                        answers.put(exc.code)

            threads = [threading.Thread(target=ask, args=(w,)) for w in (
                live.hold, live.advance, live.reset, live.hold, lambda: live.want(30), live.advance)]
            for t in threads:
                t.start()
            gate.wait(10)
            time.sleep(0.002 * turn)
            live.close()
            for t in threads:
                t.join(20)
                self.assertFalse(t.is_alive())
            self.assertTrue(live.join(10))
            got = [answers.get_nowait() for _ in range(120)]
            self.assertLessEqual(set(got), {"done", "cancel"})

    def test_repeated_runs_leave_nothing(self):
        import psutil

        asset, me, told = self.scene()[1], psutil.Process(), queue.Queue()
        count = me.num_handles if os.name == "nt" else me.num_fds

        def cycle(times):
            for i in range(times):
                live = LiveRun(asset, RunSettings(duration=1.0), lambda *a: told.put(a))
                if i % 3:
                    told.get(timeout=20)
                    live.advance(2)
                live.close()
                self.assertTrue(live.join(10))
            while not told.empty():
                told.get_nowait()

        cycle(6)
        threads, handles = threading.active_count(), count()
        cycle(30)
        self.assertEqual(threading.active_count(), threads)
        self.assertLessEqual(count(), handles + 5)


@unittest.skipUnless(os.getenv("SLAI_WORKER_PYTHON"), "requires installed worker")
class PhysicalJoints(unittest.TestCase):
    """F07: the rig as a mechanism. A replay of the clip would reach its keys whatever the physics says."""

    setUp = test_documents.DocumentsTest.setUp

    def cell(self):
        return self.d.compile(self.d.copy(library.read("environments/test_cell.sgeo"), "Cell", approved=True))[0]

    def test_contacts_and_evidence(self):
        """Measured contact forces carry the weight, and the exported file proves the run."""
        asset = self.cell()
        run = run_of(asset, RunSettings(duration=4.0))
        run.advance(1000)
        crate = next(i for i, p in enumerate(run.parts) if p.object == next(
            o.id for o in asset.info.objects if o.name == "Crate"))
        found = [f for _, f, _, b in run.touching(run.tick) if b == crate]
        weight = run.parts[crate].body.mass * 9.81
        self.assertGreaterEqual(len(found), 3)
        self.assertAlmostEqual(float(np.sum(found, 0)[2]), weight, delta=weight * 0.02)
        self.assertEqual(run.touching(run.tick)[0][0].shape, (3,))
        self.assertEqual([i for i, _ in run.pushed(1)], [i for i, m in enumerate(run.moves) if m])
        self.assertEqual((run.pushed(0), run.pushed(60)), ([], []))
        folder = Path(self.root).parent
        report.save(run, folder / "run.json")
        report.save(run, folder / "run.csv")
        data = json.loads((folder / "run.json").read_bytes())
        self.assertEqual((data["trajectory_sha256"], data["document_sha256"]), (run.digest(), asset.info.sha256))
        self.assertEqual((len(data["rows"]), len(data["events"])), (241, len(run.events)))
        self.assertTrue(all(len(r) == len(data["columns"]) for r in data["rows"]))
        with open(folder / "run.csv", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertAlmostEqual(float(rows[-1]["Crate z_m"]), float(run.frames[-1][crate][2, 3]))
        again = run_of(asset, RunSettings.model_validate(data["settings"]))
        again.advance(data["ticks"])
        self.assertEqual(again.digest(), data["trajectory_sha256"])
        limited = run_of(asset, RunSettings(scenario="articulated", duration=0.5))
        with mock.patch("slai_engine.simulation.run.POINT_LIMIT", 40):
            limited.advance(1000)
        self.assertIsNone(limited.touching(limited.tick))
        report.save(limited, folder / "arm.csv")
        head = (folder / "arm.csv").read_text().splitlines()
        self.assertIn("Shoulder effort_N m", head[0])
        self.assertEqual(len(head), 32)

    def test_clip_and_gravity(self):
        asset = self.cell()
        names = {o.name: o.id for o in asset.info.objects}
        settings = RunSettings(scenario="articulated", duration=2.0)
        run = run_of(asset, settings)
        run.advance(1000)
        player = Player(asset.info, clip=clip_of(asset.info.rig))
        wanted = player.evaluate(2.0)[2]
        for joint in ("Shoulder", "Elbow", "Wrist"):
            self.assertAlmostEqual(run.joint(run.tick, names[joint])[0], wanted[names[joint]], delta=0.06)
        self.assertGreater(abs(run.joint(run.tick, names["Shoulder"])[2]), 50)  # it carries the arm
        rest = {s.id: np.reshape(s.frame, (4, 4)) for s in asset.index.surfaces}
        np.testing.assert_allclose(run.matrices(0)[run.order.index(names["Plinth"])], rest[names["Plinth"]], atol=1e-8)
        for oid in run.order:
            np.testing.assert_allclose(
                run.matrices(0)[run.order.index(oid)], player.evaluate(0)[0][player.nodes[oid]] @ np.linalg.inv(
                    Player(asset.info).evaluate(0)[0][player.nodes[oid]]) @ rest[oid], atol=1e-6)
        limp = run_of(asset, settings.model_copy(update={"motors": "off"}))
        limp.advance(1000)
        height = [r.matrices(r.tick)[r.order.index(names["Palm"])][2, 3] for r in (run, limp)]
        self.assertGreater(height[0], height[1] + 0.2)
        again = run_of(asset, settings)
        again.advance(1000)
        self.assertEqual(again.digest(), run.digest())


if __name__ == "__main__":
    unittest.main()
