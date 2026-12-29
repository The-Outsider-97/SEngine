"""Registered tasks, their contracts and stored evidence. No worker needed."""

import math
import os
import tempfile
import unittest
from pathlib import Path
from typing import Annotated, get_args, get_origin
from uuid import uuid4

import numpy as np
from pydantic import ValidationError

from slai_engine import _native as native
from slai_engine.api.contracts.requests import Control, LearningStatus, Request
from slai_engine.api.contracts.services import SERVICES, permitted
from slai_engine.domain.contracts.behavior import Binding, Bindings, Game
from slai_engine.domain.contracts.environment import DropParameters, ReachParameters, scenario_hash
from slai_engine.domain.contracts.experiment import Axis, ExperimentSpec
from slai_engine.domain.contracts.training import DRAWN_SEEDS, HELD_OUT_SEEDS, Budget, TrainingSpec
from slai_engine.experiments.protocol import plan, seeds
from slai_engine.games.game_project import GameProject, standard
from slai_engine.games.play_session import Play
from slai_engine.projects.project_manager import Project
from slai_engine.projects.records import Records
from slai_engine.simulation.recording import record
from slai_engine.simulation.tasks import TASKS, Reach, make, replay
from slai_engine.training.dataset import baseline, chooser, drive, verify
from slai_engine.utils.engine_errors import EngineError

BOTH = (ReachParameters(), DropParameters())


def played(parameters, seed, controller="random"):
    task = make(parameters)
    task.reset(seed)
    score, actions = drive(task, chooser(controller, seed))
    return task, score, actions


class Determinism(unittest.TestCase):
    def test_same_seed_same_states(self):
        for p in BOTH:
            _, score, actions = played(p, 7)
            one, first = replay(p, 7, actions)
            two, second = replay(p, 7, actions)
            self.assertEqual(first, second)
            self.assertEqual(first[-1], score.digest)
            self.assertEqual(one.totals, two.totals)
            self.assertGreater(len(set(first)), len(first) // 2)
            self.assertTrue(verify(p, actions, score))
            self.assertFalse(verify(p, actions[:1], score))
            self.assertFalse(verify(p, actions, score.model_copy(update={"seed": 8})))

    def test_reset_forgets_the_last_episode(self):
        for p in BOTH:
            task = make(p)
            fresh = task.reset(3), task.digest()
            drive(task, chooser("random", 1))
            self.assertEqual((task.reset(3), task.digest()), fresh)

    def test_noise_belongs_to_the_seed(self):
        p = ReachParameters(noise=0.05)
        a, b = make(p), make(p)
        self.assertEqual(a.reset(5), b.reset(5))
        first = a.observe()
        self.assertEqual(a.observe(), first, "one reading per decision")
        a.step(0), b.step(0)
        self.assertEqual(a.observe(), b.observe())
        self.assertNotEqual(a.observe(), first)
        # The reference controller sees the same noisy reading, so its episodes repeat too.
        a.reset(6)
        score, actions = drive(a, chooser("reference", 6))
        self.assertTrue(verify(p, actions, score))
        self.assertNotEqual(make(ReachParameters()).reset(5), b.reset(5))

    def test_branch_is_isolated(self):
        for p in BOTH:
            task = make(p)
            task.reset(11)
            for _ in range(4):
                task.step(1)
            before, stamp = task.digest(), task.instant()
            twin = task.branch()
            self.assertEqual(twin.digest(), before)
            self.assertNotEqual(twin.instant().world, stamp.world)
            drive(twin, chooser("random", 2))
            self.assertEqual((task.digest(), task.instant()), (before, stamp))
            other = task.branch()
            for action in (1, 2, 0):
                self.assertEqual(task.step(action), other.step(action))
            self.assertEqual(task.digest(), other.digest())

    def test_recording_matches_the_episode(self):
        for p in BOTH:
            _, score, actions = played(p, 9, "reference")
            film = record(p, 9, actions)
            self.assertEqual(film.score, score)
            self.assertEqual(film.frames.shape[1:], (len(film.solids), 4, 4))
            self.assertEqual(len(film.marks), len(actions))
            self.assertLessEqual(len(film.frames) - 1, len(actions) * TASKS[p.task].environment.decision_ticks)


class Rules(unittest.TestCase):
    def test_illegal_and_stale_actions(self):
        for p in BOTH:
            task = make(p)
            with self.assertRaises(native.Conflict):
                task.step(0)
            task.reset(1)
            old = task.instant()
            for bad in (-1, 99, True, 0.0, None):
                with self.assertRaises(ValueError):
                    task.step(bad)
            self.assertEqual(task.instant(), old)
            task.step(0, old)
            with self.assertRaises(native.Conflict):
                task.step(0, old)
            for bad in (-1, 2**31, 1.0, True):
                with self.assertRaises(ValueError):
                    task.reset(bad)

    def test_joint_limits_mask_actions(self):
        task = make(ReachParameters(horizon=200))
        task.reset(1)
        while task.mask()[3] and not task.done:  # elbow up as far as it may go
            task.step(3)
        self.assertFalse(task.done)
        with self.assertRaises(ValueError):
            task.step(3)
        self.assertLessEqual(abs(task.command[1] - task.angles()[1]), Reach.LAG + 1e-9)

    def test_reward_terms(self):
        for p in BOTH:
            task = make(p)
            task.reset(4)
            start, total = task.distance, 0.0
            choose = chooser("random", 4)
            while not task.done:
                reward, terms, terminated, truncated = task.step(choose(task))
                self.assertEqual(set(terms), set(task.environment.reward))
                self.assertAlmostEqual(reward, math.fsum(terms.values()), places=12)
                self.assertFalse(terminated and truncated)
                total += reward
            # Progress is a potential difference, so no detour can collect more of it.
            factor = 2.0 if p.task == "arm-reach" else 1.0
            self.assertAlmostEqual(task.totals["progress"], factor * (start - task.distance), places=9)
            with self.assertRaises(native.Conflict):
                task.step(0)

    def test_collision_ends_the_episode(self):
        task = make(ReachParameters(horizon=200))
        task.reset(1)
        while not task.done:
            mask = task.mask()
            task.step(2 if mask[2] else 4 if mask[4] else 0)
        self.assertEqual(task.outcome, "collision")
        self.assertLess(task.totals["collision"], 0)

    def test_weak_motors_and_payload_change_the_motion(self):
        def lowest(**values):
            task = make(ReachParameters(**values))
            task.reset(2)
            while not task.done and task.decisions < 20:
                task.step(0)
            return task.grip()[2]

        rest = Reach.points((0, 0, 0))[2][1]
        self.assertAlmostEqual(lowest(), rest, delta=0.002)
        self.assertLess(lowest(payload=10, torque=0.2), rest - 0.05)

    def test_grip_follows_the_exact_geometry(self):
        task = make(ReachParameters())
        task.reset(3)
        for action in (1, 1, 4, 4, 5, 5, 0, 0):
            task.step(action)
            x, y, z = task.grip()
            np.testing.assert_allclose((x, z), Reach.points(task.angles())[2], atol=1e-6)
            self.assertAlmostEqual(y, 0, places=9)

    def test_reference_beats_random(self):
        for p in BOTH:
            good = baseline(p, "reference", "fixed", range(1_000_000_000, 1_000_000_020))
            bad = baseline(p, "random", "fixed", range(1_000_000_000, 1_000_000_020))
            self.assertGreater(good.success, 0.8)
            self.assertLess(bad.success, 0.4)
            self.assertGreater(good.reward, bad.reward)


class Contracts(unittest.TestCase):
    def test_fingerprints(self):
        arm, ball = (TASKS[p.task].environment for p in BOTH)
        self.assertNotEqual(arm.schema, ball.schema)
        self.assertNotEqual(arm.schema, arm.model_copy(update={"decision_ticks": 5}).schema)
        self.assertNotEqual(scenario_hash(arm, ReachParameters()), scenario_hash(arm, ReachParameters(payload=1)))
        for wrong in (dict(gravity=float("nan")), dict(tolerance=9), dict(horizon=1), dict(extra=1), dict(payload="2")):
            with self.assertRaises(ValidationError):
                ReachParameters(**wrong)

    def test_seed_ranges_never_meet(self):
        spec = TrainingSpec.preset(ReachParameters())
        train = spec.seeds(0, 2**20 - 1)
        fixed, held = spec.evaluation("fixed"), spec.evaluation("held-out")
        study = [seeds(ExperimentSpec(kind="compare", parameters=ReachParameters(), controllers=("random",), seed=s))
                 for s in (0, 1, 399_999)]
        self.assertFalse(set(fixed) & set(train) or set(held) & set(train) or set(fixed) & set(held))
        for part in study:
            self.assertFalse(set(part) & (set(held) | set(fixed) | set(train)))
            self.assertFalse(any(s in DRAWN_SEEDS for s in part))
        self.assertTrue(DRAWN_SEEDS.start in HELD_OUT_SEEDS and DRAWN_SEEDS.stop == HELD_OUT_SEEDS.stop)
        self.assertFalse(any(s in DRAWN_SEEDS for s in HELD_OUT_SEEDS[:500]))  # the largest final evaluation
        with self.assertRaises(ValueError):
            spec.seeds(2**20 - 2, 4)

    def test_budgets(self):
        for wrong in (dict(lanes=0), dict(lanes=49), dict(updates=5001), dict(minutes=0), dict(updates=1000)):
            with self.assertRaises(ValidationError):
                Budget(**wrong)

    def test_experiment_design(self):
        base = dict(parameters=ReachParameters(), controllers=("reference",))
        sweep = ExperimentSpec(kind="sweep", axis=Axis(name="payload", values=(0, 5)), **base)
        self.assertEqual([c.parameters.payload for c in plan(sweep)], [0, 5])
        cells = plan(ExperimentSpec(kind="sensitivity", **base))
        self.assertEqual(cells[0].parameters, base["parameters"])
        for cell in cells[1:]:
            self.assertAlmostEqual(getattr(cell.parameters, cell.parameter) - getattr(cells[0].parameters, cell.parameter),
                                   cell.delta)
            self.assertNotEqual(cell.delta, 0)
        for wrong in (dict(kind="sweep"), dict(kind="sweep", axis=Axis(name="payload", values=(99,))),
                      dict(kind="sweep", axis=Axis(name="force", values=(1,))),
                      dict(kind="compare", controllers=("policy",)), dict(kind="compare", controllers=("random",) * 2)):
            with self.assertRaises(ValidationError):
                ExperimentSpec(**{**base, **wrong})


class Catalogue(unittest.TestCase):
    """The list of worker operations is closed and matches the wire contract."""

    def test_every_wire_operation_is_listed(self):
        body = Request.model_fields["body"].annotation
        kinds = [k for k in get_args(body)] if get_origin(body) is not Annotated else get_args(get_args(body)[0])
        wire = {op for kind in kinds for op in get_args(kind.model_fields["op"].annotation)}
        self.assertEqual(wire - set(SERVICES), {"hello", "stop", "learning.train", "document.write"})
        self.assertFalse(set(SERVICES) - wire)

    def test_sessions(self):
        status = LearningStatus(op="learning.status", job=uuid4(), grant="x" * 20)
        self.assertEqual([m for m in ("read", "edit", "lab", "train") if permitted(status, m)], ["lab", "train"])
        self.assertIsNone(permitted(Control(op="learning.train"), "train"))
        disguised = Control.model_construct(op="learning.status")
        self.assertIsNone(permitted(disguised, "train"))
        self.assertEqual(SERVICES["learning.checkpoint"].sessions, {"train"})


class Stored(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.project = Project.create(Path(tmp.name).resolve() / "p")
        self.addCleanup(self.project.close)
        self.root, self.id = self.project.root, self.project.manifest.project

    def test_damaged_records_are_refused(self):
        records = Records(self.root, "game", Game)
        records.save("play", Game(project=self.id))
        path = self.root / "game/play.json"
        good = path.read_bytes()
        for bad in (good[:-3], good.replace(b'"format":1', b'"format":2'), b"{}", b"", good + b" "):
            path.write_bytes(bad)
            with self.assertRaises(EngineError):
                records.load("play")
            self.assertEqual(records.all(), ({}, ["play"]))
        path.write_bytes(good)
        self.assertEqual(records.load("play").project, self.id)
        for name in ("../project", "A", "", "a/b"):
            with self.assertRaises(EngineError):
                records.load(name)

    def test_a_root_spelled_differently_gets_its_folders(self):
        link = self.root.parent / "link"
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(self.root), str(link))
        else:
            link.symlink_to(self.root, target_is_directory=True)
        Records(link, "game/deep", Game).save("play", Game(project=self.id))
        self.assertEqual(Records(self.root, "game/deep", Game).load("play").project, self.id)

    def test_keys_and_rounds(self):
        game = GameProject(self.root, self.id)
        self.assertEqual(game.bindings("arm-reach"), standard("arm-reach"))
        mine = Bindings(task="arm-reach", keys=(Binding(key="I", action="elbow.up"),))
        game.bind(mine)
        with self.assertRaises(EngineError):
            game.bind(Bindings(task="arm-reach", keys=(Binding(key="I", action="fly"),)))
        for bad in ((("ab", "hold"),), (("I", "hold"), ("I", "elbow.up"))):
            with self.assertRaises(ValidationError):
                Bindings(task="arm-reach", keys=tuple(Binding(key=k, action=a) for k, a in bad))
        play = Play(DropParameters(), 5, "reference")
        while not play.done:
            play.turn()
        game.add(play.finish())
        again = GameProject(self.root, self.id)
        self.assertEqual(again.bindings("arm-reach"), mine)
        self.assertEqual(again.best("drop-target"), again.game.rounds[0])
        with self.assertRaises(EngineError):
            GameProject(self.root, uuid4())


class Player(unittest.TestCase):
    def test_refused_keys_do_not_move_the_world(self):
        play = Play(ReachParameters(horizon=200), 1)
        while play.task.mask()[3]:
            play.turn(3)
        before = play.task.digest(), play.task.decisions
        with self.assertRaises(EngineError):
            play.act(3)
        with self.assertRaises(EngineError):
            play.act(42)
        self.assertEqual((play.task.digest(), play.task.decisions), before)
        self.assertEqual(play.decisions["rejected"], 2)
        with self.assertRaises(EngineError):
            play.finish()

    def test_a_policy_round_needs_a_policy(self):
        with self.assertRaises(EngineError):
            Play(ReachParameters(), 1, "policy")


class Drives(unittest.TestCase):
    def test_limits_and_validation(self):
        task = make(ReachParameters())
        task.reset(1)
        world, stamp, joint = task.world, task.snap.stamp, task.joints[0]
        for bad in (native.Drive(joint, 9.0, 1, 1, 1), native.Drive(joint, 0, -1, 1, 1),
                    native.Drive(task.mark, 0, 1, 1, 1), native.Drive(joint, math.nan, 1, 1, 1)):
            with self.assertRaises((ValueError, native.NativeError)):
                world.step(stamp, 1, [], [], [bad])
        self.assertEqual(world.snapshot().stamp.tick, stamp.tick)
        snap = world.step(stamp, 1, [], [], [native.Drive(joint, 0.3, 1e5, 10, 50)])
        effort = next(p.effort for p in snap.poses if p.id == joint)
        self.assertLessEqual(abs(effort), 50 + 1e-9)

    def test_worlds_are_separate(self):
        task = make(DropParameters())
        task.reset(1)
        other = task.world.fork()
        mine = task.snap.poses[1].id
        with self.assertRaises((ValueError, native.NativeError, native.Conflict)):
            other.step(other.snapshot().stamp, 1, [native.Force(mine, (1, 0, 0))])
        with self.assertRaises(native.Conflict):
            other.step(task.snap.stamp, 1)


if __name__ == "__main__":
    unittest.main()
