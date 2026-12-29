"""User-defined environments: from an authored scene to a trained and deployed policy."""

import contextlib
import io
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

import numpy as np

import test_documents
from test_training import LEARNS, Bench
from slai_engine import _native as native
from slai_engine.assets import library
from slai_engine.bootstrap import main
from slai_engine.domain.contracts.asset import Add, Animate, Body, Collider, Component
from slai_engine.domain.contracts.authored import (
    Compiled, Contacts, Definition, Event, EventsGoal, JointGoal, Motor, Range, ReachGoal, Start, SurviveGoal, Thruster,
    Timer, Touch, Zone,
)
from slai_engine.domain.contracts.rig import Clip, Joint, Keyframe, Rig, Track
from slai_engine.domain.contracts.experiment import Axis, ExperimentPackage, ExperimentSpec, PolicyVersion
from slai_engine.domain.contracts.training import FIXED_SEEDS, Budget, TrainingSpec
from slai_engine.experiments.evidence import Evidence
from slai_engine.games.play_session import Play
from slai_engine.projects.environments import Environments, assemble, draft
from slai_engine.projects.project_manager import Project
from slai_engine.projects.records import sealed
from slai_engine.rigging.animation import Player
from slai_engine.rigging.kinematics import chain, reach
from slai_engine.simulation.authored import register
from slai_engine.simulation.recording import record
from slai_engine.simulation.scene import build, compile_scene, matrix
from slai_engine.simulation.tasks import make, task_named
from slai_engine.training.dataset import baseline, chooser, drive, repeat
from slai_engine.training.model_registry import measured
from slai_engine.utils.engine_errors import EngineError

WORKER = os.environ.get("SLAI_ROOT") and os.environ.get("SLAI_WORKER_PYTHON")


def at(x=0.0, y=0.0, z=0.0):
    m = np.eye(4)
    m[:3, 3] = x, y, z
    return tuple(map(float, m.flat))


def cart_pole(documents):
    """A cart on a rail with a pole that no motor drives. Returns (handle, {name: id})."""
    ids = {n: uuid4() for n in ("Rail", "Carriage", "Cart", "Hinge", "Pole")}
    box = Component(collider=Collider(type="box"))

    def heavy(mass):
        return Component(body=Body(mass=mass), collider=Collider(type="box"))

    handle = documents.copy(library.read("templates/empty.sgeo"), "Cart and pole", approved=True)
    changes = [
        Add(op="add", id=ids["Rail"], name="Rail", shape="box", size=(4.0, 0.1, 0.1), transform=at(z=0.5), component=box),
        Add(op="add", id=ids["Carriage"], name="Carriage", shape="group", transform=at(z=0.7)),
        Add(op="add", id=ids["Cart"], name="Cart", parent=ids["Carriage"], shape="box", size=(0.4, 0.3, 0.2),
            transform=at(), component=heavy(2.0)),
        Add(op="add", id=ids["Hinge"], name="Hinge", parent=ids["Carriage"], shape="group", transform=at(z=0.12)),
        Add(op="add", id=ids["Pole"], name="Pole", parent=ids["Hinge"], shape="box", size=(0.06, 0.06, 1.0),
            transform=at(z=0.5), component=heavy(0.2)),
        Animate(op="animate", value=Rig(joints=(
            Joint(object=ids["Carriage"], kind="prismatic", axis=(1.0, 0.0, 0.0), lower=-1.5, upper=1.5),
            Joint(object=ids["Hinge"], kind="revolute", axis=(0.0, 1.0, 0.0), lower=-1.5, upper=1.5)))),
    ]
    return documents.edit(handle, changes, approved=True), ids


def balance(document, ids, **values):
    return Definition(**{**dict(
        id=uuid4(), name="Balance the pole", document=document, goal=SurviveGoal(),
        motors=(Motor(joint=ids["Carriage"], step=0.05, effort=60.0, bandwidth=20.0, lead=0.25),),
        rules=(Range(joint=ids["Hinge"], lower=-0.4, upper=0.4),), watch=(ids["Hinge"],),
        start=Start(joints=0.04), decision_ticks=3, horizon=100), **values})


@unittest.skipUnless(WORKER, "requires installed worker")
class SceneCase(unittest.TestCase):
    """Two real documents, compiled once for the class."""

    @classmethod
    def setUpClass(cls):
        class Host(test_documents.DocumentsTest):
            def runTest(self):
                pass

        host = Host()
        host.setUp()
        cls.addClassCleanup(host.doCleanups)
        cls.d = host.d
        cls.cell = cls.d.compile(cls.d.copy(library.read("environments/test_cell.sgeo"), "Cell", approved=True))[0]
        handle, cls.ids = cart_pole(cls.d)
        cls.cart = cls.d.compile(handle)[0]
        cls.arm = {o.name: o.id for o in cls.cell.info.objects}

    def reach(self, **values):
        arm = self.arm
        return Definition(**{**dict(
            id=uuid4(), name="Reach", document=self.cell.info.document,
            motors=tuple(Motor(joint=arm[j], step=0.06, effort=e, lead=0.3) for j, e in
                         (("Shoulder", 600.0), ("Elbow", 250.0), ("Wrist", 80.0))),
            goal=ReachGoal(object=arm["Palm"], point=(0.09, 0.0, 0.0), center=(0.9, 0.0, 1.1), half=(0.6, 0.3, 0.6),
                           reachable=True, clear=0.2),
            rules=(Contacts(objects=(arm["Shoulder"],)),), tolerance=0.06), **values})

    def refused(self, reason, work):
        with self.assertRaises(EngineError) as caught:
            work()
        self.assertEqual(caught.exception.reason, reason, caught.exception)


class Scenes(SceneCase):
    def test_parts_follow_the_document(self):
        scene = compile_scene(self.cell)
        kinds = {p.name: p.kind for p in scene.parts}
        self.assertEqual({k for k, v in kinds.items() if v == "hinge"},
                         {"shoulder", "elbow", "wrist", "finger-left", "finger-right"})
        self.assertEqual((kinds["crate"], kinds["ground"], kinds["forearm"]), ("free", "static", "weld"))
        self.assertEqual({m.object for m in scene.mounts}, {o.id for o in self.cell.info.objects})
        crate = next(p for p in scene.parts if p.name == "crate")
        self.assertEqual((crate.mass, crate.friction), (2.0, 0.5))
        self.assertEqual(scene, compile_scene(self.cell))

    def test_a_joint_that_comes_before_other_solids(self):
        """The native engine makes bodies level by level. What touches at rest is still told apart correctly."""
        ids = {n: uuid4() for n in ("Hinge", "Plate", "Lamp")}
        box = Component(collider=Collider(type="box"))
        d = self.d
        handle = d.edit(d.copy(library.read("templates/empty.sgeo"), "Order", approved=True), [
            Add(op="add", id=ids["Hinge"], name="Hinge", shape="group", transform=at(z=1.0),
                component=Component(collider=Collider(type="box", size=(0.2, 0.2, 0.2)))),
            Add(op="add", id=ids["Plate"], name="Plate", shape="box", size=(1.0, 1.0, 0.1), transform=at(z=0.88),
                component=box),
            Add(op="add", id=ids["Lamp"], name="Lamp", shape="box", size=(0.2, 0.2, 0.2), transform=at(x=5.0),
                component=box),
            Animate(op="animate", value=Rig(joints=(
                Joint(object=ids["Hinge"], kind="revolute", axis=(0.0, 1.0, 0.0), lower=-1.0, upper=1.0),))),
        ], approved=True)
        parts = compile_scene(d.compile(handle)[0]).parts
        self.assertEqual([p.name for p in parts], ["hinge", "hinge-body", "plate", "lamp"])
        self.assertEqual([[parts[k].name for k in p.apart] for p in parts], [[], ["plate"], [], []])

    def test_native_joints_move_like_the_rig(self):
        """The same joint values give the same pose in the rig and in the physics engine, for every object."""
        rng = np.random.default_rng(5)
        for asset in (self.cell, self.cart):
            info, scene = asset.info, compile_scene(asset)
            player = Player(info)
            still = player.evaluate(0)[0]
            frames = {s.id: np.reshape(s.frame, (4, 4)) for s in asset.index.surfaces}
            world, handles, entities = build(scene.parts)
            joints = [i for i, p in enumerate(scene.parts) if p.joint]
            for _ in range(4):
                values = {i: float(rng.uniform(0.6 * scene.parts[i].lower, 0.6 * scene.parts[i].upper)) for i in joints}
                for i, v in values.items():
                    entities[i].angle = v
                world.apply(world.snapshot().stamp, [native.Edit(handles[i], entities[i]) for i in joints])
                snap = world.snapshot()
                poses = dict(zip((h.slot for h in snap.ids()), snap.matrices().reshape(-1, 4, 4)))
                expected = player.evaluate(0, {scene.parts[i].object: v for i, v in values.items()})[0]
                for mount in scene.mounts:
                    if mount.part is None or scene.parts[mount.part].kind == "free":
                        continue
                    row = player.nodes[mount.object]
                    drawn = expected[row] @ np.linalg.inv(still[row]) @ frames[mount.object]
                    found = poses[handles[mount.part].slot] @ matrix(mount.position, mount.rotation)
                    np.testing.assert_allclose(found, drawn, atol=1e-6, err_msg=mount.name)

    def test_inverse_kinematics(self):
        """Every point that some pose reaches is found again, inside the limits."""
        info, palm = self.cell.info, self.arm["Palm"]
        player, joints = Player(info), chain(info, info.rig, self.arm["Palm"])
        self.assertEqual([j.object for j in joints], [self.arm[n] for n in ("Wrist", "Elbow", "Shoulder")])
        rest = player.evaluate(0)[2]
        rng = np.random.default_rng(3)
        missed = 0
        for _ in range(40):
            pose = {j.object: rng.uniform(j.lower, j.upper) for j in joints}
            point = player.evaluate(0, pose)[0][player.nodes[palm]][:3, 3]
            found, miss = reach(player, 0, rest, joints, palm, point)
            here = player.evaluate(0, found)[0][player.nodes[palm]][:3, 3]
            self.assertAlmostEqual(float(np.linalg.norm(here - point)), miss, places=9)
            self.assertTrue(all(j.lower <= found[j.object] <= j.upper for j in joints))
            missed += miss > 0.002
        self.assertLessEqual(missed, 2)
        # Out of reach: the arm stretches towards the point.
        far = np.array((9.0, 0.0, 1.0))
        found, miss = reach(player, 0, rest, joints, palm, far)
        shoulder = player.evaluate(0)[0][player.nodes[self.arm["Shoulder"]]][:3, 3]
        here = player.evaluate(0, found)[0][player.nodes[palm]][:3, 3]
        self.assertGreater(here[0], shoulder[0] + 0.5)
        self.assertGreater(miss, 7)

    def test_joints_without_a_motor_follow_a_clip(self):
        """A clip repeats during the episode, also in a copy of the world. Without one nothing changes."""
        handle, ids = cart_pole(self.d)
        wag = Clip(id=uuid4(), name="Wag", duration=0.5, tracks=(Track(object=ids["Hinge"], property="joint", keys=(
            Keyframe(time=0.0, value=(0.0,)), Keyframe(time=0.25, value=(0.6,)), Keyframe(time=0.5, value=(0.0,)))),))
        rig = self.d.compile(handle)[0].info.rig
        asset = self.d.compile(self.d.edit(handle, [Animate(op="animate", value=Rig(joints=rig.joints, clips=(wag,)))],
                                           approved=True))[0]
        values = dict(goal=JointGoal(joint=ids["Carriage"], lower=0.8, upper=1.2), rules=(), start=Start())
        plain = assemble(asset, balance(asset.info.document, ids, **values))[0]
        self.assertNotIn(b'"clip"', plain.data)
        self.assertNotIn(b'"follow"', plain.data)
        definition = balance(asset.info.document, ids, clip=wag.id, **values)
        compiled, kind = assemble(asset, definition)
        self.assertEqual(Compiled.model_validate_json(compiled.data).key, compiled.key)
        hinge = compiled.scene.joint(ids["Hinge"])
        self.assertEqual([(f.part, len(f.values)) for f in compiled.follow], [(hinge, 30)])
        task = kind(compiled.parameters())
        task.reset(1)
        seen = []
        for _ in range(40):  # two seconds
            task.step(0)
            seen.append(task.table[task.row[hinge]][0])
        for lap in range(1, 4):  # up and back in each lap
            self.assertGreater(max(seen[10 * lap:10 * lap + 10]), 0.35)
            self.assertLess(min(seen[10 * lap:10 * lap + 10]), 0.2)
        twin = task.branch()
        for _ in range(12):
            task.step(0), twin.step(0)
        self.assertEqual(task.table[task.row[hinge]], twin.table[twin.row[hinge]])
        self.refused("environment_clip", lambda: assemble(asset, definition.model_copy(update={"clip": uuid4()})))

    def test_what_a_scene_cannot_do(self):
        ids = self.ids
        document = self.cart.info.document
        self.refused("environment_joint", lambda: assemble(self.cart, balance(
            document, ids, watch=(ids["Rail"],))))
        self.refused("environment_range", lambda: assemble(self.cart, balance(
            document, ids, goal=JointGoal(joint=ids["Carriage"], lower=0.0, upper=9.0))))
        self.refused("environment_still", lambda: assemble(self.cart, balance(
            document, ids, rules=(Zone(object=ids["Rail"], center=(0.0, 0.0, 0.0), half=(1.0, 1.0, 1.0)),))))
        self.refused("environment_solid", lambda: assemble(self.cart, balance(
            document, ids, rules=(Contacts(objects=(uuid4(),)),))))
        self.refused("environment_thruster", lambda: assemble(self.cart, balance(
            document, ids, motors=(), thrusters=(Thruster(body=ids["Rail"], force=1.0),))))
        self.refused("environment_targets", lambda: assemble(self.cell, self.reach(goal=self.reach().goal.model_copy(
            update={"center": (50.0, 0.0, 0.0)}))))
        with self.assertRaises(EngineError):
            assemble(self.cell, balance(document, ids))  # another document
        for wrong in (dict(motors=()), dict(rules=()), dict(watch=(ids["Hinge"],) * 2)):
            with self.assertRaises(ValueError):
                balance(document, ids, **wrong)


class Physics(SceneCase):
    """The compiled scene against results that can be calculated."""

    def world(self, **options):
        config = native.Config()
        config.dt, config.gravity = 1 / 240, (0.0, 0.0, options.pop("gravity", -9.81))
        world, handles, entities = build(compile_scene(self.cart).parts, config=config, **options)
        rows = {p.name: i for i, p in enumerate(compile_scene(self.cart).parts)}
        return world, handles, entities, rows

    def test_pendulum_period(self):
        """A pole that hangs from a locked cart swings with the period of a physical pendulum."""
        world, handles, entities, rows = self.world(gravity=9.81)  # gravity upwards, so upright is stable
        hinge, cart = rows["hinge"], rows["carriage"]
        entities[hinge].angle = 0.05
        world.apply(world.snapshot().stamp, [native.Edit(handles[hinge], entities[hinge])])
        world.start()
        snap, crossings, last = world.snapshot(), [], 0.05
        order = [h.slot for h in snap.ids()]
        row = order.index(handles[hinge].slot)
        lock = [native.Drive(handles[cart], 0.0, 22000.0, 440.0, 1e5)]  # 100 rad/s for 2.2 kg
        for tick in range(1, 1500):
            snap = world.step(snap.stamp, 1, (), (), lock)
            angle = float(snap.joints()[row, 0])
            if last > 0 >= angle:
                crossings.append(tick - angle / (angle - last))
            last = angle
        measured = (crossings[-1] - crossings[0]) / (len(crossings) - 1) / 240
        inertia = 0.2 * (1.0**2 + 0.06**2) / 12 + 0.2 * 0.5**2
        self.assertAlmostEqual(measured, 2 * math.pi * math.sqrt(inertia / (0.2 * 9.81 * 0.5)), delta=0.01)

    def test_force_moves_the_whole_mechanism(self):
        world, handles, _, rows = self.world(gravity=0.0)
        world.start()
        snap = world.step(world.snapshot().stamp, 1, [native.Force(handles[rows["cart"]], (11.0, 0.0, 0.0))])
        slot = [h.slot for h in snap.ids()].index(handles[rows["carriage"]].slot)
        # The pole tips back, so the cart gains more than F / (m + M) and less than F / M.
        gained = float(snap.joints()[slot, 1]) * 240
        inertia = 0.2 * (1.0**2 + 0.06**2) / 12 + 0.2 * 0.5**2
        self.assertAlmostEqual(gained, 11.0 / (2.2 - (0.2 * 0.5) ** 2 / inertia), places=3)

    def test_friction_stops_a_pushed_crate(self):
        """The crate of the test cell slides v²/2μg after a push. MuJoCo combines friction with the larger value."""
        parts = compile_scene(self.cell).parts
        config = native.Config()
        config.dt = 1 / 240
        world, handles, _ = build(parts, config=config, friction=0.25)
        crate = next(i for i, p in enumerate(parts) if p.name == "crate")
        world.start()
        snap = world.snapshot()
        row = [h.slot for h in snap.ids()].index(handles[crate].slot)
        snap = world.step(snap.stamp, 24, [native.Force(handles[crate], (0.0, -18.0, 0.0))])
        speed, start = -float(snap.velocities()[row, 1]), float(snap.matrices()[row, 7])
        snap = world.step(snap.stamp, 480)
        friction = 0.25 * max(p.friction for p in parts if p.name in ("ground", "crate"))
        self.assertLess(abs(float(snap.velocities()[row, 1])), 1e-3)
        self.assertAlmostEqual(start - float(snap.matrices()[row, 7]), speed**2 / (2 * friction * 9.81), delta=0.005)


class Tasks(SceneCase):
    def environments(self):
        crate = self.arm["Crate"]
        document = self.cell.info.document
        push = Definition(id=uuid4(), name="Push", document=document, thrusters=(Thruster(body=crate, force=25.0),),
                          goal=ReachGoal(object=crate, center=(2.2, 0.0, 0.0), half=(0.5, 0.8, 0.0)), tolerance=0.1)
        turn = Definition(id=uuid4(), name="Turn", document=document,
                          motors=(Motor(joint=self.arm["Shoulder"], step=0.05, effort=600.0, lead=0.25),),
                          goal=JointGoal(joint=self.arm["Shoulder"], lower=-0.5, upper=0.5), tolerance=0.04,
                          start=Start(joints=0.2))
        return ((self.cell, self.reach()), (self.cell, push), (self.cell, turn),
                (self.cart, balance(self.cart.info.document, self.ids)))

    def test_every_goal_can_be_reached_and_repeats(self):
        for asset, definition in self.environments():
            with self.subTest(definition.name):
                compiled, kind = assemble(asset, definition)
                p = compiled.parameters(noise=0.01)
                found = {c: baseline(p, c, "fixed", FIXED_SEEDS[:8]) for c in ("reference", "random")}
                self.assertGreaterEqual(found["reference"].success, 0.75)
                self.assertGreater(found["reference"].reward, found["random"].reward)
                task = make(p)
                task.reset(7)
                final, actions = drive(task, chooser("random", 7))
                self.assertEqual(repeat(p, 7, actions), final)
                self.assertEqual(len(task.observe()), len(task.environment.observation))
                self.assertTrue(all(math.isfinite(v) for v in task.measures().values()))
                self.assertIs(task_named(compiled.task), kind)
                task.reset(8)
                task.step(0)
                twin = task.branch()
                self.assertEqual(task.step(0), twin.step(0))
                self.assertEqual(task.trajectory, twin.trajectory)

    def test_rules_end_an_episode(self):
        compiled, _kept = assemble(self.cart, balance(self.cart.info.document, self.ids))
        task = make(compiled.parameters())
        task.reset(1)
        while not task.done:
            task.step(0)
        self.assertEqual((task.outcome, task.success), ("out-of-range", False))
        self.assertEqual(task.totals["failure"], -1.0)
        arm = self.reach(rules=(Zone(object=self.arm["Palm"], center=(0.9, 0.0, 1.4), half=(0.3, 0.3, 0.3)),))
        compiled, _kept = assemble(self.cell, arm)
        task = make(compiled.parameters())
        task.reset(1)
        while not task.done:
            mask = task.mask()
            task.step(2 if mask[2] else 0)  # shoulder down
        self.assertEqual(task.outcome, "left-zone")

    def stages(self, **values):
        arm = self.arm

        def zone(x, z):
            return Zone(object=arm["Palm"], center=(x, 0.0, z), half=(0.09, 0.3, 0.09))

        return self.reach(**{**dict(goal=EventsGoal(), rules=(), events=(
            Event(name="Above", when=zone(0.75, 1.5)),
            Event(name="Too early", when=zone(1.15, 0.9), ends="", reward=0.0),
            Event(name="Down", when=zone(1.15, 0.9), after=0, ends="won", reward=2.0),
            Event(name="Hit the crate", when=Touch(object=arm["Palm"], other=arm["Crate"]), ends="lost"))), **values})

    def test_events_form_stages(self):
        compiled, kind = assemble(self.cell, self.stages())
        parameters = compiled.parameters()
        self.assertEqual(kind.environment.outcomes, ("won", "lost", "timeout"))
        good, luck = (baseline(parameters, c, "fixed", FIXED_SEEDS[:3]) for c in ("reference", "random"))
        self.assertEqual((good.success, luck.success), (1.0, 0.0))
        task = make(parameters)
        task.reset(5)
        drive(task, chooser("reference", 5))
        first = task.measures()
        self.assertEqual((task.outcome, first["event.1"], first["event.3"]), ("won", 1.0, 1.0))
        self.assertGreaterEqual(task.totals["events"], 3.0)
        # The second place alone does not win: the stage before it has to happen first.
        skipped, _ = assemble(self.cell, self.stages(events=(
            Event(name="Never", when=Timer(seconds=400)), Event(name="Now", when=Timer(seconds=1.0), reward=0.5),
            Event(name="End", when=Timer(seconds=2.0), after=1, ends="lost"),
            Event(name="Win", when=Timer(seconds=0.0), after=0, ends="won"))))
        task = make(skipped.parameters())
        task.reset(1)
        while not task.done:
            task.step(0)
        self.assertEqual((task.outcome, task.success, task.decisions), ("lost", False, 20))
        self.assertAlmostEqual(task.totals["events"], 0.5)
        self.assertLess(task.totals["failure"], 0)

    def test_the_reference_bends_a_stretched_arm(self):
        """From a straight arm no single joint brings the hand nearer to its own base."""
        compiled, _ = assemble(self.cell, self.reach(rules=(), motors=tuple(
            Motor(joint=self.arm[n], step=0.1, lead=0.5, effort=400) for n in ("Shoulder", "Elbow"))))
        task = make(compiled.parameters())
        task.reset(3)
        straight = {i: 0.0 for i in task.plan.joints}
        hand, base = task.forward(straight), task.frame(task.plan.scene.joint(self.arm["Shoulder"]))
        spot = tuple(h + 0.35 * (base[k][3] - h) for k, h in enumerate(hand))
        aim = task.aim._replace(target=spot)
        pose = task.solve(aim)
        values = {**straight, **dict(zip((i for i, _ in task.plan.motors), pose))}
        for i in task.plan.joints:
            if i not in [m for m, _ in task.plan.motors]:
                values[i] = task.table[task.row[i]][0]
        self.assertLess(math.dist(task.forward(values), spot), task.settings.tolerance)
        self.assertEqual(task.solve(aim), pose)

    def test_a_branch_has_its_own_events(self):
        compiled, _ = assemble(self.cell, self.stages())
        task = make(compiled.parameters())
        task.reset(5)
        for _ in range(4):
            task.step(task.reference())
        twin = task.branch()
        drive(twin, chooser("reference", 5))
        self.assertTrue(twin.success)
        self.assertEqual(task.happened, [False] * 4)
        drive(task, chooser("reference", 5))
        self.assertEqual(task.trajectory, twin.trajectory)

    def test_events_must_make_sense(self):
        for wrong in (dict(events=()), dict(events=(Event(name="a", when=Timer(seconds=1), after=0, ends="won"),))):
            with self.assertRaises(ValueError):
                self.stages(**wrong)
        self.refused("environment_still", lambda: assemble(self.cell, self.stages(events=(
            Event(name="a", when=Touch(object=self.arm["Ground"], other=self.arm["Palm"]), ends="won"),))))

    def test_parameters_change_the_physics(self):
        compiled, _kept = assemble(self.cell, self.environments()[1][1])

        def pushed(**values):
            task = make(compiled.parameters(**values))
            task.reset(3)
            for _ in range(3):
                task.step(1)
            return task.measures()["point.x"]

        self.assertGreater(pushed(mass=0.5), pushed())
        self.assertGreater(pushed(), pushed(mass=1.5))
        self.assertGreater(pushed(strength=2.0), pushed())
        self.assertGreater(pushed(), pushed(latency=2))
        self.assertNotEqual(make(compiled.parameters()).scenario, make(compiled.parameters(mass=2.0)).scenario)


class Store(SceneCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_files(self):
        store = Environments(self.root)
        definition = store.save(balance(self.cart.info.document, self.ids))
        compiled = store.freeze(self.cart, definition)
        self.assertEqual(Compiled.model_validate_json(compiled.data), compiled)
        again = Environments(self.root)
        self.assertEqual((again.list()[0], again.all()), ([definition], [compiled]))
        # A frozen environment is what it was, whatever happens to the definition afterwards.
        again.save(definition.model_copy(update={"horizon": 50}))
        self.assertEqual(again.get(compiled.key).definition.horizon, 100)
        self.assertNotEqual(again.freeze(self.cart, again.load(definition.id)).key, compiled.key)
        path = self.root / f"environments/compiled/{compiled.key}.json"
        path.write_bytes(path.read_bytes().replace(b'"mass":2.0', b'"mass":3.0'))
        damaged = Environments(self.root)
        self.assertEqual(damaged.damaged, [compiled.key])
        self.refused("environment_missing", lambda: damaged.get(compiled.key))
        self.assertEqual(len(damaged.tidy(set())), 1)
        self.assertEqual(damaged.all(), [])

    def test_unused_environments_are_released(self):
        import gc

        compiled, kind = assemble(self.cart, balance(self.cart.info.document, self.ids))
        self.assertIs(register(compiled), kind)
        del kind
        gc.collect()
        self.refused("environment_missing", lambda: make(compiled.parameters()))


class Drafts(SceneCase):
    """Every scene that can move gets a first environment that works at once."""

    def test_the_draft_can_be_solved(self):
        crate = self.d.compile(self.d.copy(library.read("geometry/crate.sgeo"), "Crate", approved=True))[0]
        for asset, goal in ((self.cell, "joint"), (self.cart, "joint"), (crate, "reach")):
            with self.subTest(goal=goal, scene=asset.info.name):
                compiled, kind = assemble(asset, draft(asset, "First"))
                self.assertEqual(compiled.definition.goal.kind, goal)
                good, luck = (baseline(compiled.parameters(), c, "fixed", FIXED_SEEDS[:10]).success
                              for c in ("reference", "random"))
                self.assertGreaterEqual(good, 0.9)
                self.assertLess(luck, good - 0.3)

    def test_a_scene_that_cannot_move(self):
        ground = self.d.compile(self.d.copy(library.read("environments/ground.sgeo"), "Ground", approved=True))[0]
        self.refused("environment_still_scene", lambda: draft(ground, "Nothing"))


class CommandLine(test_documents.DocumentsTest):
    """From a scene to checked episodes without the editor."""

    test_buffers_cache_and_native = test_transaction = test_hostile_and_versions = None
    test_cancel_stale = test_spadra = test_dependency_and_expansion = test_incremental = None
    test_undo_survives_a_restart = None

    def test_environment(self):
        handle, ids = cart_pole(self.d)
        self.d.close()
        file = self.root.parent / "balance.json"
        flags = ["--slai-root", self.upstream, "--worker-python", self.python, "--state-dir", str(self.args[3]),
                 "--key-file", str(self.args[4])]

        def run(*words, code=0):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                found = main([words[0], *words[1:], "--project", str(self.root)])
            self.assertEqual(found == 0, code == 0, err.getvalue())
            return [json.loads(line) for line in out.getvalue().splitlines()]

        run("environment", "draft", "--document", str(handle.reference.artifact_id), "--file", str(file), *flags)
        made = Definition.model_validate_json(file.read_bytes())
        self.assertEqual({m.joint for m in made.motors}, {ids["Carriage"], ids["Hinge"]})
        file.write_text(balance(made.document, ids, id=made.id).model_dump_json())
        run("environment", "save", "--file", str(file))
        self.assertEqual([r["name"] for r in run("environment", "list")], ["Balance the pole"])
        checked, = run("environment", "check", "--id", str(made.id), "--episodes", "5", *flags)
        self.assertEqual([r["success"] for r in checked["results"]], [1.0, 0.0])
        rows = run("play", "--environment", str(made.id), "--driver", "reference", "--seed", "2", *flags)
        self.assertEqual(rows[-1]["outcome"], "survived")
        rows = run("experiment", "--environment", str(made.id), "--episodes", "4", *flags)
        self.assertTrue(rows[-1]["reproduced"])
        run("train", "--environment", str(made.id), *flags, code=1)  # training was not allowed
        # The experiment moves to another project, with the environment it was measured in.
        saved, = run("evidence", "list")
        package, table = (self.root.parent / f"evidence.{end}" for end in ("json", "csv"))
        for path in (package, table):
            run("evidence", "export", "--id", saved["id"], "--file", str(path))
        self.assertEqual(len(table.read_text().splitlines()), 1 + saved["episodes"])
        run("evidence", "export", "--id", saved["id"], "--file", str(table), code=1)  # never replaces a file
        other = self.root.parent / "elsewhere"
        Project.create(other).close()

        def bring(path, code=0):
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(["evidence", "import", "--project", str(other), "--file", str(path)]) == 0, code == 0)
            return [json.loads(line) for line in out.getvalue().splitlines()]

        data = package.read_bytes()
        false = ExperimentPackage.model_validate_json(data[86:-2])
        group = false.experiment.groups[0]
        score = group.scores[0].model_copy(update={"reward": group.scores[0].reward + 1})
        group = group.model_copy(update={"scores": (score, *group.scores[1:])})
        false = false.model_copy(update={"experiment": false.experiment.model_copy(
            update={"groups": (group, *false.experiment.groups[1:])})})
        for name, bad in (("cut", data[:-9]), ("changed", data.replace(b'"seed":', b'"sead":')), ("false", sealed(false))):
            path = self.root.parent / f"{name}.json"
            path.write_bytes(bad)
            bring(path, code=1)
        self.assertEqual(Evidence(other).all(), ([], []))
        self.assertEqual(bring(package)[0]["exact"], saved["episodes"])
        bring(package, code=1)  # it is there already
        self.assertEqual(str(Evidence(other).all()[0][0].id), saved["id"])
        run("environment", "remove", "--id", str(made.id))
        self.assertEqual(run("environment", "list"), [])
        self.assertTrue(all(r["reproduced"] for r in run("reproduce")))


@unittest.skipUnless(LEARNS, "needs the SLAI worker environment with its training packages")
class Deployment(SceneCase):
    """The phase 10 gate: a new environment is trained, judged on unseen episodes, deployed, moved and resumed."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.bench = Bench(tmp.name)
        cls.addClassCleanup(cls.bench.close)
        cls.lab = cls.bench.lab
        cls.compiled = cls.lab.environments.freeze(cls.cart, balance(cls.cart.info.document, cls.ids))
        cls.parameters = cls.compiled.parameters()
        spec = TrainingSpec.preset(cls.parameters)
        spec = spec.model_copy(update={"budget": Budget(updates=40, lanes=16, evaluate_every=20, evaluation_episodes=16)})
        cls.spec = spec
        cls.job = cls.lab.train(spec, "Balancer")
        assert cls.job.join(240)
        cls.policy = cls.lab.registry.policy(cls.job.model)
        cls.best = cls.policy.best

    def test_it_learns_and_generalises(self):
        self.assertEqual(self.job.progress.state, "finished", self.job.progress.message)
        first = measured(self.policy.versions[0], "policy", "fixed")
        held = measured(self.best, "policy", "held-out")
        chance = measured(self.best, "random", "held-out")
        self.assertGreater(measured(self.best, "policy", "fixed").reward, first.reward)
        self.assertGreater(held.success, chance.success + 0.3)
        self.assertEqual(held.verified, len(held.scores))
        self.assertFalse({s.seed for s in held.scores} & {s.seed for s in measured(self.best, "policy", "fixed").scores})

    def test_the_policy_runs_in_the_same_environment(self):
        job = self.lab.policy(self.best.model, self.best.checkpoint.version)
        try:
            play = Play(self.parameters, 1_150_000_000, "policy", job)
            while not play.done:
                play.turn()
        finally:
            job.stop()
        done = play.finish()
        self.assertEqual(done.policy.version, self.best.checkpoint.version)
        self.lab.game.add(done)
        again = record(done.parameters, done.score.seed, done.actions)
        self.assertEqual(again.score, done.score)
        advice = self.lab.advise(player := Play(self.parameters, 1_150_000_001))
        player.commit(advice, self.lab.worker("simulation.study"))
        self.assertEqual(player.advised, 1)
        self.assertEqual(self.lab.game.bindings(self.compiled.task).task, self.compiled.task)

    def test_experiments(self):
        wanted = PolicyVersion(model=self.best.model, version=self.best.checkpoint.version,
                               parameter_hash=self.best.checkpoint.policy.parameter_hash)
        for spec in (
            ExperimentSpec(kind="sweep", parameters=self.parameters, controllers=("policy", "random"), policy=wanted,
                           axis=Axis(name="mass", values=(0.8, 1.2)), episodes=4),
            ExperimentSpec(kind="sensitivity", parameters=self.parameters, controllers=("random",), episodes=2),
            ExperimentSpec(kind="random", parameters=self.parameters, controllers=("random",), episodes=3),
        ):
            with self.subTest(spec.kind):
                run = self.lab.experiment(spec, spec.kind)
                self.assertTrue(run.join(120))
                self.assertEqual(run.status.state, "finished", run.status.message)
                self.assertTrue(run.status.result.verified)
                self.assertTrue(self.lab.evidence.reproduce(run.status.result))

    def test_another_project(self):
        """A package brings its environment along. Nothing else is needed to run the policy elsewhere."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp).resolve() / "balancer.json"
            self.lab.export_policy(self.best.model, self.best.checkpoint.version, path)
            other = Bench(tmp, "other")
            try:
                done = other.lab.import_policy(path)
                self.assertTrue(done.confirmed)
                self.assertEqual(done.exact, done.episodes)
                self.assertEqual(other.lab.environments.get(self.compiled.key), self.compiled)
                self.assertEqual(other.lab.registry.policies()[0].best.checkpoint.policy, self.best.checkpoint.policy)
            finally:
                other.close()

    def test_stop_and_resume(self):
        spec = self.spec.model_copy(update={"budget": Budget(updates=400, lanes=16, evaluate_every=0,
                                                             evaluation_episodes=4)})
        job = self.lab.train(spec, "Balancer", model=self.best.model, version=self.best.checkpoint.version)
        while not job.progress.points and job.active:
            job.join(0.05)
        job.stop()
        self.assertTrue(job.join(60))
        self.assertEqual(job.progress.state, "stopped", job.progress.message)
        last = self.lab.registry.policy(job.model).versions[-1]
        self.assertGreater(last.checkpoint.policy.step, self.best.checkpoint.policy.step)
        self.assertEqual(last.restored_from, self.best.checkpoint.version)


if __name__ == "__main__":
    unittest.main()
