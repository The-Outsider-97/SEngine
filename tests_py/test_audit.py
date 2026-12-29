"""Regression tests for the audit findings of 22 December 2026. Each name starts with its finding."""

import dataclasses
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock
from uuid import uuid4

from test_training import BALL, LEARNS, Bench, LabCase, small
from slai_engine.api.contracts.requests import LearningStore, Open
from slai_engine.api.endpoints import jobs
from slai_engine.domain.contracts.environment import DropParameters, ReachParameters, scenario_hash
from slai_engine.domain.contracts.behavior import Played
from slai_engine.domain.contracts.experiment import Axis, Experiment, ExperimentSpec, Group, PolicyVersion
from slai_engine.domain.contracts.training import (
    HELD_OUT_SEEDS, MANUAL_SAVES, Checkpoint, Evaluation, PolicyRef, Score, SeedRange, TrainingSpec, VersionRecord,
)
from slai_engine.experiments.evidence import Evidence, Reproduction
from slai_engine.experiments.protocol import wilson
from slai_engine.games.game_project import GameProject
from slai_engine.games.play_session import Advice, Play
from slai_engine.integrations.slai import client
from slai_engine.simulation.tasks import environment_of, make
from slai_engine.training import dataset, portable
from slai_engine.training.dataset import chooser, drive, judge, repeat
from slai_engine.training.environment_adapter import Lanes, LearningJob
from slai_engine.training.model_registry import (
    Registry, across, compare, extended, leaked, measured, meet, trained,
)
from slai_engine.training.trainer import Clock, TimeUp, Trainer
from slai_engine.utils.engine_errors import EngineError
from slai_engine.projects.records import sealed
from slai_engine.utils.engine_helpers import digest


def record(success, *, parameters=BALL, seeds=range(1_000_000_000, 1_000_000_004), step=1, model=None, project=None):
    """A saved version with `success` wins on the fixed seeds. Test data for the registry only."""
    environment = environment_of(parameters)
    scenario = scenario_hash(environment, parameters)
    policy = PolicyRef(parameter_hash=digest(b"%d" % step), state_hash=digest(b"s%d" % step), step=step, episodes=step,
                       transitions=step)
    scores = tuple(Score(seed=s, outcome="on-target" if i < success else "missed", success=i < success, reward=1.0 * success,
                         decisions=5, distance=0.1, digest="0" * 64) for i, s in enumerate(seeds))
    return VersionRecord(
        model=model or uuid4(), job=uuid4(), name="P", project=project or uuid4(), project_revision=1, slai="0" * 40,
        sengine="0", engine=environment.engine, python="3", spec=TrainingSpec(parameters=parameters), scenario=scenario,
        checkpoint=Checkpoint(version=f"s{step:08d}-{policy.state_hash[:12]}", checkpoint="c", policy=policy,
                              schema_hash=environment.schema, created=f"2026-01-{step:02d}"),
        evaluations=(Evaluation(controller="policy", split="fixed", scenario=scenario, policy=policy, scores=scores),),
        seconds=1.0, stopped="budget")


class Selection(unittest.TestCase):
    """F14 and F15 without a worker: which records may be compared at all."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.registry, self.model, self.project = Registry(Path(tmp.name)), uuid4(), uuid4()

    def policy(self, *records):
        for r in records:
            self.registry.save(r)
        return self.registry.policy(self.model)

    def test_f14_an_easier_scenario_does_not_outrank_a_harder_one(self):
        easy = record(4, parameters=DropParameters(tolerance=0.5), step=1, model=self.model)
        hard = record(2, parameters=DropParameters(tolerance=0.05), step=2, model=self.model)
        found = self.policy(easy, hard)
        self.assertEqual(found.best.checkpoint.version, hard.checkpoint.version)
        self.assertEqual(len(found.comparable), 1)
        with self.assertRaises(EngineError):
            compare(easy, hard)

    def test_f14_other_seeds_are_another_exam(self):
        few = record(2, seeds=range(1_000_000_000, 1_000_000_002), step=1, model=self.model)
        many = record(3, step=2, model=self.model)
        self.assertEqual(self.policy(few, many).best.checkpoint.version, many.checkpoint.version)
        self.assertEqual(compare(few, many), {})

    def runs(self, *seeds, episodes=160, **values):
        """One finished training job for each learner seed."""
        out = []
        for n, seed in enumerate(seeds):
            made = record(3, step=n + 1)
            policy = made.checkpoint.policy.model_copy(update={"episodes": episodes})
            found = made.evaluations[0].model_copy(update={"policy": policy})
            held = found.model_copy(update={"split": "held-out", "scores": tuple(
                s.model_copy(update={"seed": HELD_OUT_SEEDS[i]}) for i, s in enumerate(found.scores))})
            made = made.model_copy(update=dict(
                spec=made.spec.model_copy(update={"learner": made.spec.learner.model_copy(update={"seed": seed})}),
                checkpoint=made.checkpoint.model_copy(update={"policy": policy}), evaluations=(found, held), **values))
            self.registry.save(made)
            out.append(self.registry.policy(made.model))
        return out

    def test_e04_two_learner_seeds_with_the_same_episodes_are_one_run(self):
        a, b, c = self.runs(1, 901, 2)
        self.assertEqual(trained(a.best), trained(b.best))
        self.assertEqual(trained(a.best)[0], SeedRange(first=2**20, count=160))
        self.assertEqual(len(across([a, c]).versions), 2)
        with self.assertRaises(EngineError) as caught:
            across([a, b])
        self.assertEqual(caught.exception.reason, "same_episodes")

    def test_e04_what_a_run_grew_from_counts_as_well(self):
        whole = SeedRange(first=2**20, count=100), SeedRange(first=2 * 2**20 + 100, count=60)
        old, = self.runs(1)
        grown, = self.runs(2, trained=whole)
        with self.assertRaises(EngineError):
            across([old, grown])

    def test_e04_ranges(self):
        first = extended((), range(10, 26))
        self.assertEqual(extended(first, range(26, 42)), (SeedRange(first=10, count=32),))
        both = extended(first, range(100, 116))
        self.assertEqual([(r.first, r.count) for r in both], [(10, 16), (100, 16)])
        self.assertTrue(meet(both, (SeedRange(first=115, count=1),)))
        self.assertFalse(meet(both, (SeedRange(first=26, count=74),)))

    def test_e04_an_exam_that_was_practised_is_refused(self):
        good = record(2, model=self.model)
        seeds = [s.seed for s in good.evaluations[0].scores]
        self.registry.save(good)
        for bad in (good.model_copy(update={"trained": (SeedRange(first=seeds[-1], count=1),)}),
                    record(2, model=self.model, seeds=range(2**20, 2**20 + 1))):
            self.assertTrue(leaked(bad))
            with self.assertRaises(EngineError):
                self.registry.save(bad)

    def test_e04_records_from_before_stay_readable(self):
        """The bytes of an earlier record, without the new fields."""
        made = record(2, model=self.model)
        old = VersionRecord.model_validate_json(made.model_dump_json(exclude={"trained", "conditions"}))
        self.assertEqual((old.trained, old.conditions, old), (None, None, made))

    def test_f15_mixed_or_foreign_evidence_is_refused(self):
        good = record(2, model=self.model, project=self.project)
        other = record(4, parameters=DropParameters(tolerance=0.5), step=1, model=self.model)
        mixed = good.model_copy(update={"evaluations": (*good.evaluations, other.evaluations[0].model_copy(
            update={"split": "held-out"}))})
        with self.assertRaises(EngineError):
            self.registry.save(mixed)
        changed = good.model_copy(update={"checkpoint": good.checkpoint.model_copy(update={
            "policy": good.checkpoint.policy.model_copy(update={"parameter_hash": "f" * 64})})})
        with self.assertRaises(EngineError):
            self.registry.save(changed)
        self.registry.save(good)
        version = good.checkpoint.version
        self.assertEqual(Registry(self.registry.root, self.project).load(self.model, version), good)
        foreign = Registry(self.registry.root, uuid4())
        with self.assertRaises(EngineError) as caught:
            foreign.load(self.model, version)
        self.assertEqual((caught.exception.code, foreign.policies()), ("asset", []))
        # A file under the name of another version is reported, not used.
        path = self.registry.records(self.model).path(version)
        path.with_name("s00000009-" + "a" * 12 + ".json").write_bytes(path.read_bytes())
        self.assertEqual(self.registry.policy(self.model).damaged, ("s00000009-" + "a" * 12,))


class LargestRecords(unittest.TestCase):
    """The longest results that the limits permit can be written and read back whole."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    @staticmethod
    def score(i):
        return Score(seed=2**31 - 1 - i, outcome="stopped-by-the-operator", success=False, reward=-1234.5678901234567 - i,
                     decisions=200, distance=0.12345678901234567, digest=digest(b"%d" % i), trajectory=digest(b"t%d" % i))

    def test_experiment(self):
        axis = Axis(name="payload", values=tuple(0.1 + 0.05 * i for i in range(24)))
        parameters = ReachParameters()
        spec = ExperimentSpec(kind="sweep", parameters=parameters, controllers=("policy", "reference", "random"), axis=axis,
                              policy=PolicyVersion(model=uuid4(), version="s00000001-" + "0" * 12, parameter_hash="0" * 64),
                              episodes=69)
        groups = tuple(Group(
            label="p" * 80, controller=c, provider="SimulationAgent", parameters=spec.vary("payload", v), scenario="0" * 64,
            scores=tuple(self.score(i) for i in range(69)), success=0.123456789012345678, interval=(-1 / 3, 1 / 3),
            reward=-1 / 3, distance=1 / 3, success_interval=(1 / 7, 1 / 3), tracks=("v" * 200,) * 69, verified=69)
            for v in axis.values for c in spec.controllers)
        whole = Experiment(
            id=uuid4(), name="n" * 80, project=uuid4(), project_revision=1, slai="0" * 40, engine="e" * 40, created="c" * 40,
            spec=spec, groups=groups, replay=(31,) * 200, verified=True, seconds=1.0, schema_hash="0" * 64,
            sengine="s" * 40, build=dataset.build())
        self.assertEqual(whole.episodes, 4968)
        evidence = Evidence(self.root)
        evidence.save(whole)
        self.assertEqual(evidence.all(), ([whole], []))

    def test_policy_version(self):
        small_ = record(1)
        rows = tuple(self.score(i) for i in range(500))
        evaluations = tuple(small_.evaluations[0].model_copy(update={"scores": rows, "verified": 500}) for _ in range(8))
        whole = VersionRecord.model_validate(small_.model_copy(update={"evaluations": evaluations, "name": "n" * 80}).__dict__)
        registry = Registry(self.root)
        registry.save(whole)
        self.assertEqual(registry.load(whole.model, whole.checkpoint.version), whole)

    def test_two_hundred_rounds(self):
        project = uuid4()
        game = GameProject(self.root, project)
        played = Played(driver="player", parameters=ReachParameters(), actions=(31,) * 200, advised=200, score=self.score(0),
                        ended="e" * 40)
        game.game = game.game.model_copy(update={"rounds": (played,) * 199})
        game.add(played)
        self.assertEqual(len(GameProject(self.root, project).game.rounds), 200)
        game.add(played.model_copy(update={"advised": 0}))  # the oldest one leaves
        kept = GameProject(self.root, project).game.rounds
        self.assertEqual((len(kept), kept[-1].advised), (200, 0))


class Repeating(unittest.TestCase):
    """F42 to F45: what counts as the same episode."""

    def test_f43_rewards_endings_and_scenarios_are_part_of_the_proof(self):
        for p, how in ((BALL, "random"), (BALL, "reference"), (ReachParameters(), "random")):
            task = make(p)
            task.reset(4)
            score, actions = drive(task, chooser(how, 4))
            same = repeat(p, 4, actions)
            self.assertEqual(judge(score, same), "exact")
            for change in ({"reward": score.reward + 1e-9}, {"outcome": "invented"}, {"success": not score.success},
                           {"trajectory": "0" * 64}):
                self.assertEqual(judge(score.model_copy(update=change), same), "different", change)
            self.assertIsNone(repeat(p, 4, actions[:-1]))
            self.assertIsNone(repeat(p, 4, (*actions, 0)))
            self.assertEqual(judge(score, repeat(p, 4, actions[:-1])), "different")
        # The same motion under another rule is another episode, although the ball ends in the same place.
        strict = DropParameters(tolerance=0.01)
        task = make(BALL)
        task.reset(4)
        score, actions = drive(task, chooser("reference", 4))
        other = repeat(strict, 4, actions)
        self.assertEqual(other.digest, score.digest)
        self.assertNotEqual(other.trajectory, score.trajectory)

    def test_f44_another_build_may_only_differ_in_the_last_digits(self):
        task = make(BALL)
        task.reset(4)
        score, _ = drive(task, chooser("random", 4))
        near = score.model_copy(update={"reward": score.reward + 1e-9, "digest": "1" * 64, "trajectory": "1" * 64})
        far = near.model_copy(update={"reward": score.reward + 1e-3})
        self.assertEqual(judge(score, near), "different")
        self.assertEqual(judge(score, near, same_build=False), "equivalent")
        self.assertEqual(judge(score, far, same_build=False), "different")
        self.assertEqual(judge(score, near.model_copy(update={"decisions": 1}), same_build=False), "different")

    def test_e04_a_record_without_trajectories_proves_only_the_ending(self):
        task = make(BALL)
        task.reset(4)
        score, actions = drive(task, chooser("random", 4))
        old = score.model_copy(update={"trajectory": None})
        self.assertEqual(judge(old, score), "ending")
        self.assertEqual(judge(old.model_copy(update={"digest": "0" * 64}), score), "different")
        self.assertFalse(dataset.verify(BALL, actions, old))
        found = Reproduction(3, 3, 1, 0, 2)
        self.assertTrue(found)
        self.assertEqual(str(found), "1 of 3 episodes repeated exactly, 2 with the same final state "
                                     "(their trajectory was not recorded)")

    def test_f45_intervals(self):
        low, high = wilson(20, 20)
        self.assertAlmostEqual(low, 0.8389, places=3)
        self.assertEqual(high, 1.0)
        low, high = wilson(10, 20)
        self.assertAlmostEqual(low, 0.2993, places=3)
        self.assertAlmostEqual(high, 0.7007, places=3)


class Admission(unittest.TestCase):
    """F03 without a worker: places in the lab are given out in one step."""

    def lab(self, training=True):
        lab = object.__new__(jobs.Lab)
        lab._admission, lab._tickets, lab.closed, lab.training = threading.Lock(), set(), False, training
        return lab

    def test_f03_many_callers_one_place(self):
        for kind, places in (("training", 1), ("experiment", 1), ("policy", 3), ("question", 2)):
            lab, got, refused = self.lab(), [], []
            gate = threading.Barrier(16)

            def ask():
                gate.wait()
                try:
                    got.append(lab.admit(kind))
                except EngineError as exc:
                    refused.append(exc.reason)

            threads = [threading.Thread(target=ask) for _ in range(16)]
            [t.start() for t in threads]
            [t.join() for t in threads]
            self.assertEqual((len(got), set(refused)), (places, {"lab_busy"}), kind)
            got[0].release()
            got[0].release()  # twice does no harm
            lab.admit(kind)

    def test_f03_the_process_is_not_replaced_under_a_session(self):
        lab = self.lab()
        ticket = lab.admit("policy")
        with self.assertRaises(EngineError):
            lab.allow_training(False)
        self.assertTrue(lab.training)
        ticket.release()
        lab.allow_training(False)
        self.assertFalse(lab.training)
        lab.closed = True
        with self.assertRaises(EngineError) as caught:
            lab.admit("policy")
        self.assertEqual(caught.exception.code, "cancel")

    def test_f38_the_host_limit_counts_processes(self):
        with mock.patch.object(client, "_running", set()):
            a, b = object(), object()
            client.admit(a, 1)
            client.admit(a, 1)  # a restart of the same worker
            with self.assertRaises(EngineError) as caught:
                client.admit(b, 1)
            self.assertEqual(caught.exception.reason, "worker_limit")
            client.dismiss(a)
            client.admit(b, 1)


class Time(unittest.TestCase):
    def test_f13_pauses_do_not_count(self):
        now = [0.0]
        clock = Clock(lambda: now[0])
        now[0] = 5
        with clock.paused():
            now[0] = 100
            self.assertEqual(clock.active, 5)
        now[0] = 101
        self.assertEqual(clock.active, 6)

    def test_f13_the_deadline_is_checked_inside_an_episode(self):
        seen = []

        def gate():
            seen.append(1)
            if len(seen) > 10:
                raise TimeUp

        with self.assertRaises(TimeUp):
            dataset.baseline(ReachParameters(), "random", "fixed", range(5), gate)
        self.assertEqual(len(seen), 11)


@unittest.skipUnless(LEARNS, "needs the SLAI worker environment with its training packages")
class Limits(LabCase):
    """F13 at the worker: a host that ignores its own limits gets nowhere."""

    def open(self, spec, **values):
        job = LearningJob(self.lab.worker("learning.train"), spec, uuid4(), "train", **values)
        self.addCleanup(self.end, job)
        return job

    @staticmethod
    def end(job):
        try:
            job.stop()
        except EngineError:
            pass

    def test_f13_episodes_and_updates(self):
        job = self.open(small(updates=2, lanes=4, every=0, episodes=3))
        lanes = Lanes(BALL, 4)
        for i in range(2):
            self.assertEqual(len(lanes.run(job, range(4 * i, 4 * i + 4), "train").updates), 1)
        before = job.status()
        self.assertEqual(before.applied, 2)
        self.refused("conflict", lambda: Lanes(BALL, 4).run(job, range(8, 12), "train"))
        after = job.status()
        self.assertEqual((after.policy, after.live), (before.policy, 0))
        self.assertEqual(after.rejected["quota episodes"], 1)

    def test_f13_lanes(self):
        job = self.open(small(updates=2, lanes=2, every=0))
        self.refused("conflict", lambda: Lanes(BALL, 3).run(job, range(3), "train"))
        self.assertEqual((job.status().live, job.status().rejected["quota lanes"]), (0, 1))

    def test_f13_evaluations(self):
        spec = small(updates=1, lanes=4, every=0, episodes=1)
        job, quota = self.open(spec), spec.budget.evaluations
        lanes = Lanes(BALL, 4)
        lanes.run(job, range(quota), "evaluate")
        self.refused("conflict", lambda: lanes.run(job, [1], "evaluate"))

    def test_f13_the_lab_respects_the_host_setting(self):
        self.lab.lanes = 4
        try:
            with self.assertRaises(EngineError) as caught:
                self.lab.train(small(1, 8, 0, 2), "Wide")
            self.assertEqual(caught.exception.reason, "lane_limit")
        finally:
            self.lab.lanes = 48

    def test_f13_time_runs_out_in_every_phase(self):
        """The deadline ends baselines, batches and the last evaluation, and is reported as such."""
        real = Trainer._gate

        def run(when):
            def gate(trainer):
                if when(trainer):
                    trainer.clock.began -= 10_000  # as if hours had passed
                    trainer.moved = True
                real(trainer)

            with mock.patch.object(Trainer, "_gate", gate):
                return self.run_job(small(3, 4, 1, 3))

        first = run(lambda t: not hasattr(t, "moved"))  # inside the first baseline
        self.assertEqual((first.progress.state, len(first.progress.points)), ("timed-out", 0), first.progress.message)
        best = self.lab.registry.policy(first.model).best
        self.assertEqual(best.stopped, "time")
        self.assertIsNotNone(measured(best, "policy", "held-out"), "the allowance still measured the result")
        batch = run(lambda t: len(t.progress.points) == 1 and not hasattr(t, "moved"))
        self.assertEqual((batch.progress.state, len(batch.progress.points)), ("timed-out", 1), batch.progress.message)
        last = run(lambda t: "Selected" in t.progress.message and not hasattr(t, "moved"))
        self.assertEqual((last.progress.state, len(last.progress.points)), ("timed-out", 3))
        self.assertIn("final evaluation", last.progress.message)
        self.assertTrue(self.lab.registry.policy(last.model).versions, "saved versions stay")

    def test_f13_manual_saves_are_counted(self):
        job = self.lab.train(small(200, 4, 0, 1), "Many")
        job.pause()
        for _ in range(MANUAL_SAVES):
            job.save()
        self.refused("conflict", job.save)
        job.resume()
        job.stop()
        self.assertTrue(job.join(60))


@unittest.skipUnless(LEARNS, "needs the SLAI worker environment with its training packages")
class Weights(LabCase):
    """F15, F16, F39 and F40 with real checkpoints."""

    def trained(self, **values):
        job = self.run_job(small(2, 4, 1, 3, **values))
        self.assertEqual(job.progress.state, "finished", job.progress.message)
        return job, self.lab.registry.policy(job.model)

    def test_f14_another_scenario_starts_another_policy(self):
        job, policy = self.trained()
        start = policy.latest
        hard = DropParameters(tolerance=0.03)
        other = self.run_job(small(1, 4, 0, 3, parameters=hard), "Harder", model=job.model,
                             version=start.checkpoint.version)
        self.assertEqual(other.progress.state, "finished", other.progress.message)
        self.assertNotEqual(other.model, job.model)
        rows = self.lab.registry.policy(other.model).versions
        self.assertEqual(rows[0].checkpoint.policy, start.checkpoint.policy, "it began with the same weights")
        self.assertEqual((rows[0].origin.model, rows[0].origin.version), (job.model, start.checkpoint.version))
        self.assertEqual({v.scenario for v in rows}, {rows[0].scenario})
        self.assertEqual(rows[0].trained, start.trained)
        self.assertEqual(sum(r.count for r in rows[-1].trained), rows[-1].checkpoint.policy.episodes)
        self.assertEqual(self.lab.registry.policy(job.model).versions, policy.versions, "the first policy is untouched")

    def test_f15_other_parameters_than_the_evidence_names(self):
        job, policy = self.trained()
        saved = policy.latest
        wrong = saved.model_copy(update={"evaluations": (), "checkpoint": saved.checkpoint.model_copy(update={
            "policy": saved.checkpoint.policy.model_copy(update={"parameter_hash": "0" * 64})})})
        self.lab.registry.save(wrong)
        try:
            self.refused("asset", lambda: self.lab.policy(job.model, saved.checkpoint.version))
            again = self.run_job(small(1, 4, 0, 2), model=job.model, version=saved.checkpoint.version)
            self.assertEqual((again.progress.state, again.progress.points), ("failed", ()))
            self.assertEqual(self.lab.running, [])
        finally:
            self.lab.registry.save(saved)

    def test_f16_old_versions_stay_reachable(self):
        """More versions than one reply lists. After a rollback the next save sorts far down that list."""
        job = LearningJob(self.lab.worker("learning.train"), small(100, 1, 0, 1), uuid4(), "train")
        self.addCleanup(Limits.end, job)
        lanes, first = Lanes(BALL, 1), job.save()
        for seed in range(70):
            lanes.run(job, [seed], "train")
            job.save()
        job.restore(first)
        self.assertEqual(job.policy, first.policy)
        self.assertEqual(job.save().version, first.version, "saving the same parameters again is no new version")
        lanes.run(job, [500], "train")
        saved = job.save()
        self.assertEqual(saved.policy.step, 1)
        found = self.lab.worker("learning.train").call(LearningStore(
            op="learning.versions", model=job.model, versions=(first.version, saved.version)))
        self.assertEqual([c.version for c in found.checkpoints], [first.version, saved.version])
        self.assertEqual(found.items, 72)
        self.assertGreater(found.bytes, 0)

    def test_f39_a_save_that_was_cut_in_half_is_finished_later(self):
        real = Registry.settle
        calls = []

        def crash(registry, entry):
            calls.append(entry)
            if len(calls) == 2:
                raise EngineError("storage")
            return real(registry, entry)

        with mock.patch.object(Registry, "settle", crash):
            job = self.run_job(small(3, 4, 1, 3))
        self.assertEqual(job.progress.state, "failed")
        lost = calls[1].checkpoint.version
        registry = self.lab.registry
        self.assertNotIn(lost, registry.records(job.model).names())
        # A note whose weights were never written must not turn into a version.
        never = calls[1].model_copy(update={"checkpoint": calls[1].checkpoint.model_copy(
            update={"version": "s00000077-" + "b" * 12})})
        registry.intend(never)
        self.trained()
        self.assertEqual(registry.intents.names(), [])
        found = registry.load(job.model, lost)
        self.assertEqual(found.checkpoint.policy, calls[1].checkpoint.policy)
        self.assertNotEqual(found.checkpoint.checkpoint, "pending")
        self.assertNotIn("s00000077-" + "b" * 12, registry.records(job.model).names())
        self.lab.policy(job.model, lost).stop()

    def test_f40_only_unused_versions_are_deleted(self):
        job, policy = self.trained()
        names = [v.checkpoint.version for v in policy.versions]
        self.assertGreater(len(names), 1)
        best = policy.best.checkpoint.version
        unused = portable.removable(self.lab, job.model, 1)
        self.assertEqual(set(names) - set(unused), {best, names[-1]})
        self.assertEqual(self.lab.prune(job.model, 1), unused)
        self.assertEqual({v.checkpoint.version for v in self.lab.registry.policy(job.model).versions}, {best, names[-1]})
        found = self.lab.worker("learning.train").call(LearningStore(
            op="learning.versions", model=job.model, versions=tuple(names)))
        self.assertEqual({c.version for c in found.checkpoints}, {best, names[-1]})
        self.lab.policy(job.model, best).stop()


@unittest.skipUnless(LEARNS, "needs the SLAI worker environment with its training packages")
class Packages(unittest.TestCase):
    def test_f40_a_policy_moves_to_another_project(self):
        with tempfile.TemporaryDirectory() as tmp:
            one, two = Bench(tmp, "one"), Bench(tmp, "two")
            try:
                job = one.lab.train(small(2, 4, 1, 3), "Traveller")
                self.assertTrue(job.join(90))
                version = job.progress.best
                file = Path(tmp).resolve() / "traveller.sepolicy"
                one.lab.export_policy(job.model, version, file)
                raw = file.read_bytes()
                for secret in ("governance.key", str(one.lab.root), one.base.joinpath("governance.key").read_text()):
                    self.assertNotIn(secret.encode(), raw)
                with self.assertRaises(EngineError):
                    one.lab.export_policy(job.model, version, file)  # never replaces a file
                done = two.lab.import_policy(file, "Arrived")
                self.assertTrue(done.confirmed)
                self.assertEqual((done.episodes, done.exact), (6, 6))
                source = one.lab.registry.load(job.model, version)
                here = two.lab.registry.load(done.record.model, version)
                self.assertEqual(here.project, two.project.manifest.project)
                self.assertEqual((here.trained, here.conditions), (source.trained, source.conditions))
                self.assertEqual((here.origin.project, here.origin.model), (source.project, source.model))
                self.assertEqual(measured(here, "policy", "held-out").scores, measured(source, "policy", "held-out").scores)
                # Weights that do not belong to the evidence, and a changed file.
                package = portable.read(file)
                lie = package.record.model_copy(update={"evaluations": (), "checkpoint": package.record.checkpoint.model_copy(
                    update={"policy": package.record.checkpoint.policy.model_copy(update={"parameter_hash": "0" * 64})})})
                bad = file.with_name("bad.sepolicy")
                bad.write_bytes(sealed(package.model_copy(update={"record": lie})))
                cut = file.with_name("cut.sepolicy")
                cut.write_bytes(raw.replace(b'"seed":1', b'"seed":2', 1))
                for wrong in (bad, cut):
                    with self.assertRaises(EngineError) as caught:
                        two.lab.import_policy(wrong)
                    self.assertEqual(caught.exception.code, "asset")
                self.assertEqual(len(two.lab.registry.policies()), 1)
                self.assertEqual(two.lab.running, [])
            finally:
                one.close()
                two.close()


@unittest.skipUnless(LEARNS, "needs the SLAI worker environment with its training packages")
class Proposals(LabCase):
    def setUp(self):
        self.play = Play(BALL, 3)
        self.play.turn(1)

    def rejected(self, advice, worker=None):
        before = self.play.task.digest(), len(self.play.task.actions), self.play.advised
        self.refused("conflict", lambda: self.play.commit(advice, worker or self.lab.worker("simulation.study")))
        self.assertEqual((self.play.task.digest(), len(self.play.task.actions), self.play.advised), before)

    def test_f20_changed_and_invented_proposals(self):
        advice = self.lab.advise(self.play)
        other = next(a for a in (0, 1, 2) if a != advice.action)
        self.rejected(dataclasses.replace(advice, action=other))
        self.rejected(dataclasses.replace(advice, id=uuid4()))
        self.rejected(dataclasses.replace(advice, predictions=advice.predictions[::-1]))
        self.rejected(dataclasses.replace(advice, expires=advice.expires + 1000))
        self.rejected(Advice(**{**advice.__dict__, "id": None}))
        self.rejected(None)
        # Another round with the same state did not ask for it.
        twin = Play(BALL, 3)
        twin.turn(1)
        self.refused("conflict", lambda: twin.commit(advice, self.lab.worker("simulation.study")))
        self.play.commit(advice, self.lab.worker("simulation.study"))
        self.assertEqual((self.play.task.actions[-1], self.play.advised), (advice.action, 1))

    def test_f20_old_proposals_expire(self):
        advice = self.lab.advise(self.play)
        with mock.patch("slai_engine.games.play_session.time.monotonic", lambda: advice.expires + 1):
            self.rejected(advice)
        first, second = self.lab.advise(self.play), self.lab.advise(self.play)
        self.play.commit(second, self.lab.worker("simulation.study"))
        self.rejected(first)  # made for the state before
        self.rejected(second)

    def test_f20_governance_is_asked_before_the_effect(self):
        worker = self.lab.worker("simulation.study")
        advice = self.lab.advise(self.play)
        moves = len(self.play.task.actions)
        with mock.patch.object(worker, "call", side_effect=EngineError("authority")):
            with self.assertRaises(EngineError):
                self.play.commit(advice, worker)
        self.assertEqual(len(self.play.task.actions), moves)


@unittest.skipUnless(LEARNS, "needs the SLAI worker environment with its training packages")
class Lazy(LabCase):
    def test_f04_capabilities_start_with_their_first_use(self):
        worker = self.lab.worker("simulation.study")
        proved = self.lab.capabilities()
        self.assertEqual((proved["simulation.study"].status, proved["learning.evaluate"].status), ("ready", "deferred"))
        self.lab.worker("learning.train")
        proved = self.lab.capabilities()
        self.assertEqual((proved["learning.evaluate"].status, proved["learning.train"].status), ("ready", "ready"))
        self.assertIs(self.lab.process, worker, "the same process")
        self.assertEqual(worker.call(Open(op="capability.open", capability="simulation.study")).capabilities, proved)


@unittest.skipUnless(LEARNS, "needs the SLAI worker environment with its training packages")
class Services(LabCase):
    def test_f03_sessions_side_by_side(self):
        """A running job, a policy round and a question share the worker without harming each other."""
        done = self.run_job(small(1, 4, 0, 2))
        version = done.progress.best
        job = self.lab.train(small(12, 4, 0, 2), "Beside")
        self.refused("conflict", lambda: self.lab.train(small(), "Second"))
        self.refused("conflict", lambda: self.lab.experiment(ExperimentSpec(
            kind="compare", parameters=BALL, controllers=("random",)), "Third"))
        self.refused("conflict", lambda: self.lab.allow_training(False))
        sessions = [self.lab.policy(done.model, version) for _ in range(3)]
        self.refused("conflict", lambda: self.lab.policy(done.model, version))
        round_ = Play(BALL, 7, "policy", sessions[0])
        round_.turn()
        self.refused("conflict", lambda: self.lab.advise(round_))  # it would no longer measure the policy
        player = Play(BALL, 7)
        player.commit(self.lab.advise(player), self.lab.worker("simulation.study"))
        while not round_.done:
            round_.turn()
        played = round_.finish()
        self.assertEqual((played.policy.model, played.policy.version), (done.model, version))
        for s in sessions:
            s.stop()
        self.assertTrue(job.join(90))
        self.assertEqual((job.progress.state, job.progress.rejected), ("finished", 0), job.progress.message)
        self.assertEqual(self.lab.running, [])

    def test_f42_every_episode_is_repeated(self):
        spec = ExperimentSpec(kind="compare", parameters=BALL, controllers=("reference", "random"), episodes=30)
        real, calls = dataset.judge, []

        def once_wrong(expected, found, same_build=True):
            calls.append(1)
            return "different" if len(calls) == 7 else real(expected, found, same_build)

        with mock.patch.object(dataset, "judge", once_wrong):
            job = self.lab.experiment(spec, "Damaged")
            self.assertTrue(job.join(60))
        found = job.status.result
        self.assertEqual([g.verified for g in found.groups], [29, 30])
        self.assertFalse(found.verified)
        self.assertIn("Do not compare", job.status.message)
        job = self.lab.experiment(spec, "Whole")
        self.assertTrue(job.join(60))
        found = job.status.result
        self.assertTrue(found.verified)
        self.assertEqual((found.episodes, found.repeated), (60, 60))
        again = self.lab.evidence.reproduce(found)
        self.assertEqual((again.exact, bool(again)), (60, True))
        # A substituted ending is found, although its actions are untouched.
        group = found.groups[1]
        score = group.scores[4]
        lie = group.model_copy(update={"scores": (*group.scores[:4], score.model_copy(
            update={"success": not score.success}), *group.scores[5:])})
        self.assertFalse(self.lab.evidence.reproduce(found.model_copy(update={"groups": (found.groups[0], lie)})))


if __name__ == "__main__":
    unittest.main()
