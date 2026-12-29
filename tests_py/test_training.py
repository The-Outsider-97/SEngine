"""Governed training, evaluation and experiments with the real SLAI worker and real updates."""

import contextlib
import io
import json
import os
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock
from uuid import uuid4

from slai_engine.api.contracts.requests import (
    LearningRestore, LearningSave, LearningStart, LearningStatus, LearningStep,
)
from slai_engine.api.contracts.services import SERVICES
from slai_engine.api.endpoints.jobs import Lab
from slai_engine.bootstrap import main, make_worker
from slai_engine.domain.contracts.environment import DropParameters, ReachParameters
from slai_engine.domain.contracts.experiment import Axis, ExperimentSpec, PolicyVersion
from slai_engine.domain.contracts.training import DRAWN_SEEDS, HELD_OUT_SEEDS, Budget, SeedRange, TrainingSpec
from slai_engine.experiments.evidence import Evidence
from slai_engine.games.play_session import Play
from slai_engine.projects.project_manager import Project
from slai_engine.settings import load_settings
from slai_engine.simulation.conditions import conditions
from slai_engine.training import environment_adapter
from slai_engine.training.environment_adapter import Lanes, LearningJob
from slai_engine.training.model_registry import compare, measured
from slai_engine.utils import host
from slai_engine.utils.engine_errors import EngineError
from slai_engine.utils.engine_helpers import canonical_bytes, digest

READY = os.environ.get("SLAI_ROOT") and os.environ.get("SLAI_WORKER_PYTHON")
LEARNS = READY and subprocess.run(
    [os.environ["SLAI_WORKER_PYTHON"], "-I", "-c",
     "from importlib.util import find_spec as f; raise SystemExit(not all(map(f, ('torch', 'cv2', 'gymnasium'))))"]
).returncode == 0
BALL = DropParameters()


def small(updates=4, lanes=8, every=2, episodes=6, parameters=BALL, **learner):
    spec = TrainingSpec.preset(parameters)
    return spec.model_copy(update={
        "budget": Budget(updates=updates, lanes=lanes, evaluate_every=every, evaluation_episodes=episodes),
        "learner": spec.learner.model_copy(update=learner)})


class Bench:
    """One project with its lab."""

    def __init__(self, base, name="p", training=True, state=None):
        self.base = Path(base).resolve()
        key = self.base / "governance.key"
        if not key.exists():
            key.write_text(secrets.token_hex(32))
            key.chmod(0o600)
        root = self.base / name
        self.project = Project(root) if root.exists() else Project.create(root)
        settings = load_settings(project=root)
        self.state = self.base / (state or f"{name}-state")
        self.args = ["--slai-root", os.environ["SLAI_ROOT"], "--worker-python", os.environ["SLAI_WORKER_PYTHON"],
                     "--key-file", str(key), "--state-dir", str(self.state)]
        self.lab = Lab(self.project, lambda allowed: make_worker(
            self.project, settings, Path(os.environ["SLAI_ROOT"]), Path(os.environ["SLAI_WORKER_PYTHON"]),
            self.state, key, lab=True, training=allowed), training=training)

    def close(self):
        done = self.lab.close()
        self.project.close()
        return done


@unittest.skipUnless(LEARNS, "needs the SLAI worker environment with its training packages")
class LabCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.bench = Bench(cls.tmp.name)
        cls.addClassCleanup(cls.bench.close)
        cls.lab = cls.bench.lab

    def run_job(self, spec, name="Policy", **values):
        job = self.lab.train(spec, name, **values)
        self.assertTrue(job.join(180))
        return job

    def refused(self, code, work):
        with self.assertRaises(EngineError) as caught:
            work()
        self.assertEqual(caught.exception.code, code, caught.exception)


class Learning(LabCase):
    """What a finished job leaves behind."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.scene = cls.lab.root / "assets/keep.sgeo"
        cls.scene.parent.mkdir(exist_ok=True)
        cls.scene.write_bytes(b"authored")
        cls.job = cls.lab.train(small(30, 16, 10, 24), "Ball")
        assert cls.job.join(180)
        cls.policy = cls.lab.registry.policy(cls.job.model)

    def test_it_learns_and_proves_it_on_unseen_seeds(self):
        now = self.job.progress
        self.assertEqual((now.state, now.rejected), ("finished", 0), now.message)
        best = self.policy.best
        self.assertEqual(best.checkpoint.version, now.best)
        first = self.policy.versions[0]
        self.assertLess(measured(first, "policy", "fixed").success, 0.3)
        held = {c: measured(best, c, "held-out") for c in ("policy", "random", "reference")}
        self.assertGreater(held["policy"].success, held["random"].success + 0.4)
        for e in held.values():
            self.assertEqual([s.seed for s in e.scores], list(HELD_OUT_SEEDS[:24]))
        self.assertEqual(held["policy"].policy, best.checkpoint.policy)
        others = [v for v in self.policy.versions if v is not best]
        self.assertFalse(any(measured(v, "policy", "held-out") for v in others))
        self.assertGreater(compare(first, best)["fixed"]["success"], 0.4)

    def test_every_step_is_accounted_for(self):
        now = self.job.progress
        self.assertEqual([p.step for p in now.points], list(range(1, 31)))
        self.assertEqual(now.points[-1].episodes, 30 * 16)
        hashes = [v.checkpoint.policy.parameter_hash for v in self.policy.versions]
        self.assertEqual(len(set(hashes)), len(hashes))
        for v in self.policy.versions:
            self.assertEqual(v.checkpoint.policy.episodes, v.checkpoint.policy.step * 16)
            self.assertEqual(v.slai, self.lab.process.hello.commit)
            self.assertEqual(v.conditions, conditions(BALL))
            count = v.checkpoint.policy.episodes
            self.assertEqual(v.trained, (SeedRange(first=v.spec.seeds(0, 1).start, count=count),) if count else ())
        self.assertEqual([v.stopped for v in self.policy.versions if v is self.policy.best], ["budget"])

    def test_authored_files_do_not_change(self):
        self.assertEqual(self.scene.read_bytes(), b"authored")
        self.assertEqual(self.bench.project.manifest.revision, 1)

    def test_experiment_with_the_policy(self):
        best = self.policy.best
        ref = PolicyVersion(model=best.model, version=best.checkpoint.version,
                            parameter_hash=best.checkpoint.policy.parameter_hash)
        spec = ExperimentSpec(kind="compare", parameters=BALL, controllers=("policy", "reference", "random"), policy=ref,
                              episodes=20)
        job = self.lab.experiment(spec, "Compare")
        self.assertTrue(job.join(60))
        found = job.status.result
        self.assertEqual(job.status.state, "finished", job.status.message)
        self.assertEqual([g.provider for g in found.groups], ["LearningAgent", "SimulationAgent", "SimulationAgent"])
        seeds = [[s.seed for s in g.scores] for g in found.groups]
        self.assertTrue(seeds[0] == seeds[1] == seeds[2])
        self.assertGreater(found.groups[0].success, found.groups[2].success)
        self.assertTrue(found.verified and Evidence.reproduce(found))
        group = found.groups[0]
        cut = group.model_copy(update={"tracks": (group.tracks[0][:-3], *group.tracks[1:])})
        again = Evidence.reproduce(found.model_copy(update={"groups": (cut, *found.groups[1:])}))
        self.assertFalse(again)
        self.assertEqual((again.total, again.tried, again.exact), (60, 60, 59))
        wrong = spec.model_copy(update={"policy": ref.model_copy(update={"parameter_hash": "0" * 64})})
        job = self.lab.experiment(wrong, "Wrong hash")
        self.assertTrue(job.join(60))
        self.assertEqual(job.status.state, "failed")

    def test_random_starts_are_drawn_apart_and_shared(self):
        """Every controller gets the same drawn episodes, and no final evaluation uses one of them."""
        spec = ExperimentSpec(kind="random", parameters=BALL, controllers=("reference", "random"), episodes=30)
        job = self.lab.experiment(spec, "Drawn")
        self.assertTrue(job.join(60))
        self.assertEqual(job.status.state, "finished", job.status.message)
        one, two = ([s.seed for s in g.scores] for g in job.status.result.groups)
        self.assertEqual(one, two)
        self.assertEqual(len(set(one)), 30)
        self.assertTrue(all(s in DRAWN_SEEDS for s in one))
        self.assertEqual(job.status.result.groups[0].conditions, conditions(BALL))
        self.assertTrue(Evidence.reproduce(job.status.result))

    def test_policy_round(self):
        best = self.policy.best
        job = self.lab.policy(best.model, best.checkpoint.version)
        play = Play(BALL, HELD_OUT_SEEDS[0], "policy", job)
        while not play.done:
            play.turn()
        expected = measured(best, "policy", "held-out").scores[0]
        self.assertEqual(play.finish().score, expected)
        self.assertEqual(job.stop().policy, best.checkpoint.policy)

    def test_same_specification_same_policy(self):
        """From zero, everything that was learned repeats exactly, also in another job."""
        runs = [self.run_job(small(3, 8, 0, 4, seed=5)).progress for _ in range(2)]
        self.assertEqual(runs[0].policy, runs[1].policy)
        self.assertEqual([p.reward for p in runs[0].points], [p.reward for p in runs[1].points])
        other = self.run_job(small(3, 8, 0, 4, seed=6)).progress
        self.assertNotEqual(other.points[-1], runs[0].points[-1])

    def test_continue_a_saved_version(self):
        start = self.policy.versions[1]
        job = self.run_job(small(2, 16, 0, 4), "Ball", model=start.model, version=start.checkpoint.version)
        self.assertEqual(job.progress.state, "finished", job.progress.message)
        self.assertEqual(job.progress.points[0].step, start.checkpoint.policy.step + 1)
        self.assertIn(start.checkpoint.version,
                      [v.restored_from for v in self.lab.registry.policy(start.model).versions])

    def test_command_line_reads_the_same_results(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["policies", "--project", str(self.lab.root)]), 0)
        rows = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertIn(self.job.model.hex, out.getvalue().replace("-", ""))
        self.assertTrue(any(r.get("version") == self.policy.best.checkpoint.version for r in rows))


class Control(LabCase):
    def wait(self, ready, seconds=60):
        end = time.monotonic() + seconds
        while not ready():
            self.assertLess(time.monotonic(), end, "not reached")
            time.sleep(0.01)

    def test_pause_save_rollback_stop(self):
        job = self.lab.train(small(200, 8, 0, 6), "Steered")
        self.refused("conflict", lambda: self.lab.train(small(), "Second"))
        self.refused("conflict", lambda: self.lab.allow_training(False))
        self.wait(lambda: len(job.progress.points) >= 3)
        job.pause()
        self.wait(lambda: job.progress.state == "paused")
        still = job.progress.decisions, len(job.progress.points)
        time.sleep(0.5)
        self.assertEqual((job.progress.decisions, len(job.progress.points)), still)
        job.save()
        job.resume()
        self.wait(lambda: len(job.progress.versions) >= 2 and len(job.progress.points) > still[1] + 2)
        target = job.progress.versions[0]
        job.rollback(target.version)
        self.wait(lambda: "Rolled back" in job.progress.message)
        job.stop()
        self.assertTrue(job.join(60))
        now = job.progress
        self.assertEqual(now.state, "stopped", now.message)
        record = self.lab.registry.policy(job.model).best
        self.assertEqual(record.stopped, "user")
        self.assertIsNotNone(measured(record, "policy", "held-out"))
        self.assertTrue(any(v.restored_from == target.version for v in self.lab.registry.policy(job.model).versions))
        with self.assertRaises(EngineError):
            job.save()

    def test_worker_death_fails_the_job_and_recovers(self):
        job = self.lab.train(small(200, 8, 4, 4), "Victim")
        self.wait(lambda: len(job.progress.versions) >= 2)
        saved = [v.version for v in job.progress.versions]
        self.lab.process.process.kill()
        self.assertTrue(job.join(30))
        self.assertEqual(job.progress.state, "failed")
        policy = self.lab.registry.policy(job.model)
        self.assertTrue(set(saved[:-1]) <= {v.checkpoint.version for v in policy.versions})
        last = policy.latest
        after = self.run_job(small(1, 8, 0, 4), "Victim", model=job.model, version=last.checkpoint.version)
        self.assertEqual(after.progress.state, "finished", after.progress.message)
        self.assertEqual(after.progress.points[0].step, last.checkpoint.policy.step + 1)

    def test_time_limit(self):
        spec = small(5000, 8, 0, 4)
        spec = spec.model_copy(update={"budget": spec.budget.model_copy(update={"minutes": 0.05})})
        job = self.run_job(spec)
        self.assertEqual(job.progress.state, "timed-out", "a job that ran out of time did not complete")
        self.assertLess(len(job.progress.points), 5000)
        self.assertEqual(self.lab.registry.policy(job.model).best.stopped, "time")

    def test_stop_an_experiment(self):
        spec = ExperimentSpec(kind="sweep", parameters=ReachParameters(), controllers=("reference",), episodes=200,
                              axis=Axis(name="payload", values=tuple(range(10))))
        job = self.lab.experiment(spec, "Long")
        self.wait(lambda: job.status.groups)
        job.stop()
        self.assertTrue(job.join(30))
        self.assertEqual((job.status.state, job.status.result), ("stopped", None))
        self.assertNotIn(job.id, [e.id for e in Evidence(self.lab.root).all()[0]])


class Authority(LabCase):
    """The worker trusts no caller: every request is checked against the grant and its own records."""

    def setUp(self):
        self.worker = self.lab.worker("learning.train")
        self.job = LearningJob(self.worker, small(), uuid4(), "train")
        self.addCleanup(self.finish)

    def finish(self):
        try:
            self.job.stop()
        except EngineError:
            pass

    def body(self, lanes, **values):
        return LearningStep(**{**dict(op="learning.step", job=self.job.id, grant=self.job.grant, turn=self.job.turn + 1,
                                      lanes=tuple(lanes)), **values})

    def opened(self, count=2, seed=0):
        """Running episodes with one unanswered decision each."""
        lanes = Lanes(BALL, count)
        rows = [[uuid4(), 0, 0.0, i] for i in range(count)]
        first = [lanes._lane(i, rows[i], "train", None, lanes.tasks[i].reset(seed + i)) for i in range(count)]
        return lanes, rows, first, self.job.step(first)

    def answered(self, lanes, rows, reply):
        out = []
        for c in reply.choices:
            task, row = lanes.tasks[c.lane], rows[c.lane]
            reward, _, end, cut = task.step(c.action, c.at)
            row[1] += 1
            result = environment_adapter.Result(action=c.action, reward=reward, terminated=end, truncated=cut,
                                                outcome=task.outcome)
            out.append(lanes._lane(c.lane, row, "train", result, task.observe()))
        return out

    def test_wrong_requests_change_nothing(self):
        lanes, rows, first, reply = self.opened()
        before = self.job.status()
        good = self.answered(lanes, rows, reply)
        one = good[0]
        fake = one.result.model_copy(update={"action": (one.result.action + 1) % 3})
        moved = one.observed.model_copy(update={"at": one.observed.at.model_copy(update={"tick": 999})})
        cases = {
            "skipped turn": self.body(good, turn=self.job.turn + 2),
            "replayed turn": self.body(good, turn=self.job.turn),
            "same lane twice": self.body([one, one]),
            "same start again": self.body(first),
            "wrong sequence": self.body([one.model_copy(update={"sequence": 5})]),
            "action nobody chose": self.body([one.model_copy(update={"result": fake})]),
            "state of another tick": self.body([one.model_copy(update={"observed": moved})]),
            "mixed modes": self.body([one, good[1].model_copy(update={"mode": "evaluate"})]),
            "short observation": self.body([one.model_copy(update={
                "observed": one.observed.model_copy(update={"features": (0.0,)})})]),
            "silent end": self.body([one.model_copy(update={
                "result": one.result.model_copy(update={"terminated": True})})]),
        }
        for name, body in cases.items():
            with self.subTest(name):
                self.refused("conflict", lambda body=body: self.worker.call(body))
        after = self.job.status()
        self.assertEqual((after.policy, after.turn, after.live), (before.policy, before.turn, before.live))
        self.assertGreaterEqual(sum(after.rejected.values()), len(cases))
        self.job.step(good)  # the session is still good

    def test_a_lost_reply_can_be_asked_again(self):
        lanes, rows, _, reply = self.opened()
        body = self.body(self.answered(lanes, rows, reply))
        first = self.worker.call(body)
        self.assertEqual(self.worker.call(body), first)

    def test_invalid_rewards_are_refused_before_the_wire(self):
        _, _, first, _ = self.opened()
        for reward in (float("nan"), float("inf"), 1e9, "1"):
            with self.assertRaises(ValueError):
                environment_adapter.Result(action=0, reward=reward, terminated=False, truncated=False)

    def test_grants(self):
        start = dict(op="learning.start", model=uuid4(), job=uuid4(), purpose="train", spec=small(),
                     schema_hash=self.job.schema)
        right = digest(canonical_bytes(small().model_dump(mode="json")))
        self.refused("conflict", lambda: self.worker.call(LearningStart(**start, digest="0" * 64)))
        self.refused("asset", lambda: self.worker.call(LearningStart(**{**start, "schema_hash": "0" * 64}, digest=right)))
        old = self.job.grant
        self.refused("permission", lambda: self.worker.call(self.body(self.opened()[2], grant=old[:-4] + "AAAA")))
        self.job.expires = 0  # as if ten minutes had passed
        self.job.renew()
        self.assertNotEqual(self.job.grant, old)
        status = LearningStatus(op="learning.status", job=self.job.id, grant=old)
        self.refused("permission", lambda: self.worker.call(status))
        self.job.status()
        # A grant opens its own job only.
        other = LearningJob(self.worker, small(), uuid4(), "train")
        self.refused("permission", lambda: self.worker.call(
            LearningStatus(op="learning.stop", job=other.id, grant=self.job.grant)))
        other.stop()
        self.refused("permission", other.status)

    def test_every_listed_capability_was_proved(self):
        self.assertEqual(self.lab.capabilities()["learning.train"].status, "ready")
        for name in ("simulation.study", "learning.evaluate"):
            self.lab.worker(name)
        proved = self.lab.capabilities()
        for service in SERVICES.values():
            if "train" in service.sessions and service.capability not in ("health", "simulation.rollout"):
                self.assertEqual(proved[service.capability].status, "ready", service.operation)

    def test_one_writer_per_policy(self):
        self.refused("conflict", lambda: LearningJob(self.worker, small(), self.job.model, "train"))

    def test_evaluation_cannot_learn(self):
        self.job.save()
        saved = self.job.checkpoints[-1]
        self.job.stop()
        with self.assertRaises(ValueError):  # the exact parameters must be named
            LearningJob(self.worker, small(), self.job.model, "evaluate", saved.version)
        self.refused("asset", lambda: LearningJob(
            self.worker, small(), self.job.model, "evaluate", saved.version, policy="0" * 64))
        judge = LearningJob(self.worker, small(), self.job.model, "evaluate", saved.version,
                            policy=saved.policy.parameter_hash)
        self.addCleanup(judge.stop)
        lanes = Lanes(BALL, 2)
        rows = [[uuid4(), 0, 0.0, i] for i in range(2)]
        train = [lanes._lane(i, rows[i], "train", None, lanes.tasks[i].reset(i)) for i in range(2)]
        self.refused("conflict", lambda: judge.step(train))
        self.refused("conflict", lambda: self.worker.call(LearningSave(
            op="learning.checkpoint", job=judge.id, grant=judge.grant, policy=judge.policy.parameter_hash)))
        batch = Lanes(BALL, 4).run(judge, range(4), "evaluate")
        self.assertEqual(batch.updates, [])
        self.assertEqual(judge.policy, judge.status().policy)

    def test_checkpoints_are_bound_to_exact_parameters(self):
        saved = self.job.save()
        call = self.worker.call
        self.refused("conflict", lambda: call(LearningSave(
            op="learning.checkpoint", job=self.job.id, grant=self.job.grant, policy="0" * 64)))
        self.refused("conflict", lambda: call(LearningRestore(
            op="learning.restore", job=self.job.id, grant=self.job.grant, version=saved.version, policy="0" * 64)))
        self.refused("asset", lambda: call(LearningRestore(
            op="learning.restore", job=self.job.id, grant=self.job.grant, version="s00000009-" + "a" * 12,
            policy="0" * 64)))
        self.assertEqual(self.job.save().version, saved.version)


class Damage(LabCase):
    def test_corrupt_checkpoint_and_foreign_task(self):
        job = self.run_job(small(2, 8, 0, 4))
        best = self.lab.registry.policy(job.model).best
        version = best.checkpoint.version
        self.refused("validation", lambda: self.lab.train(
            small(parameters=ReachParameters()), "Other task", model=job.model, version=version))
        folder = self.bench.state.with_name(self.bench.state.name + "-lab") / "policies"
        files = [p for p in folder.rglob("*") if p.is_file() and version in str(p) and p.stat().st_size > 200
                 and p.suffix != ".json"]
        self.assertTrue(files, sorted(map(str, folder.rglob("*"))))
        for path in files:
            data = bytearray(path.read_bytes())
            data[len(data) // 2] ^= 0xFF
            path.write_bytes(data)
        self.refused("asset", lambda: self.lab.policy(job.model, version))
        again = self.run_job(small(2, 8, 0, 4), model=job.model, version=version)
        self.assertEqual((again.progress.state, len(again.progress.points)), ("failed", 0))
        # The project's own evidence is checked too.
        path = self.lab.registry.records(job.model).path(version)
        path.write_bytes(path.read_bytes().replace(b'"success":true', b'"success":false', 1)
                         .replace(b'"reward":', b'"reward":9', 1))
        policies = self.lab.registry.policies()
        self.assertFalse([v for p in policies if p.model == job.model for v in p.versions
                          if v.checkpoint.version == version])
        self.refused("asset", lambda: self.lab.policy(job.model, version))


class Advice(LabCase):
    def test_a_proposal_works_once_and_only_for_its_state(self):
        worker = self.lab.worker("simulation.study")
        play = Play(BALL, 3)
        play.turn(1)
        advice = play.ask(worker)
        self.assertEqual({a for a, _ in advice.predictions}, {0, 1, 2})
        # The prediction equals what really happens when the same actions run.
        twin = play.task.branch()
        reward = play.reward + twin.step(advice.action)[0]
        while not twin.done:
            reward += twin.step(twin.reference())[0]
        said = dict(advice.predictions)[advice.action]
        self.assertEqual((said.digest, said.outcome), (twin.digest(), twin.outcome))
        self.assertAlmostEqual(said.reward, reward, places=9)
        play.commit(advice, worker)
        self.assertEqual((play.advised, play.task.actions[-1]), (1, advice.action))
        self.refused("conflict", lambda: play.commit(advice, worker))
        stale = play.ask(worker)
        play.turn(0)
        before = play.task.digest()
        self.refused("conflict", lambda: play.commit(stale, worker))
        self.assertEqual(play.task.digest(), before)

    def test_a_dead_worker_makes_its_proposals_worthless(self):
        worker = self.lab.worker("simulation.study")
        play = Play(BALL, 4)
        advice = play.ask(worker)
        worker.process.kill()
        worker.process.wait(10)
        self.refused("conflict", lambda: play.commit(advice, worker))
        fresh = self.lab.worker("simulation.study")
        self.refused("conflict", lambda: play.commit(advice, fresh))


@unittest.skipUnless(LEARNS, "needs the SLAI worker environment with its training packages")
class Boundaries(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)

    def bench(self, *args, **values):
        out = Bench(self.base, *args, **values)
        self.addCleanup(out.close)
        return out

    def test_training_is_off_until_it_is_allowed(self):
        bench = self.bench(training=False)
        with self.assertRaises(EngineError) as caught:
            bench.lab.train(small(), "No")
        self.assertEqual(caught.exception.reason, "training_disabled")
        self.assertIsNone(bench.lab.process, "nothing started")
        # The worker process itself refuses too, whatever the caller claims.
        worker = bench.lab.worker("learning.evaluate")
        with self.assertRaises(EngineError) as caught:
            LearningJob(worker, small(), uuid4(), "train")
        self.assertEqual(caught.exception.code, "permission")
        bench.lab.allow_training(True)
        job = bench.lab.train(small(1, 4, 0, 2), "Yes")
        self.assertTrue(job.join(90))
        self.assertEqual(job.progress.state, "finished", job.progress.message)
        self.assertIsNot(bench.lab.process, worker)

    def test_projects_cannot_reach_each_other(self):
        one, two = self.bench("one"), self.bench("two")
        job = one.lab.train(small(1, 4, 0, 2), "Mine")
        self.assertTrue(job.join(90))
        version = job.progress.best
        with self.assertRaises(EngineError):
            two.lab.policy(job.model, version)
        # Even with the evidence copied over, the other worker does not hold the weights.
        record = one.lab.registry.records(job.model).load(version)
        two.lab.registry.save(record)
        with self.assertRaises(EngineError) as caught:
            two.lab.policy(job.model, version)
        self.assertEqual(caught.exception.code, "asset")
        mine = one.lab.policy(job.model, version)
        foreign = LearningStatus(op="learning.status", job=mine.id, grant=mine.grant)
        with self.assertRaises(EngineError) as caught:
            two.lab.worker("learning.evaluate").call(foreign)
        self.assertEqual(caught.exception.code, "permission")
        mine.stop()

    def test_restart_and_command_line(self):
        bench = self.bench()
        job = bench.lab.train(small(2, 8, 0, 4), "Kept")
        self.assertTrue(job.join(90))
        self.assertTrue(bench.close())
        common = ["--project", str(bench.lab.root)]
        best = job.progress.best

        def run(*args):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = main([args[0], *common, *args[1:]])
            return code, [json.loads(line) for line in out.getvalue().splitlines()], err.getvalue()

        code, rows, err = run("play", *bench.args, "--policy", f"{job.model}/{best}", "--seed", "5")
        self.assertEqual(code, 0, err)
        self.assertEqual((rows[-1]["driver"], rows[-1]["seed"]), ("policy", HELD_OUT_SEEDS[5]))
        code, rows, err = run("train", *bench.args, "--policy", f"{job.model}/{best}", "--updates", "1", "--lanes", "4",
                              "--evaluation-episodes", "2")
        self.assertNotEqual(code, 0)
        self.assertIn("training", err.lower())
        code, rows, err = run("train", *bench.args, "--enable-training", "--policy", f"{job.model}/{best}",
                              "--updates", "1", "--lanes", "4", "--evaluation-episodes", "2")
        self.assertEqual((code, rows[-1]["event"], rows[-1]["updates"]), (0, "result", 1), err)
        code, rows, err = run("train", *bench.args, "--enable-training", "--task", "drop-target", "--repeats", "2",
                              "--updates", "1", "--lanes", "4", "--evaluation-episodes", "2")
        self.assertEqual((code, rows[-1]["event"], rows[-1]["runs"]), (0, "repeated", 2), err)
        self.assertEqual(len(rows[-1]["held_out_success"]), 3)
        code, rows, err = run("experiment", *bench.args, "--task", "arm-reach", "--kind", "random", "--episodes", "4",
                              "--controllers", "random")
        self.assertEqual((code, rows[-1]["reproduced"]), (0, True), err)
        code, rows, err = run("reproduce")
        self.assertEqual(code, 0, err)
        self.assertTrue(rows)

    def test_cancel_while_starting(self):
        bench = self.bench()
        job = bench.lab.train(small(), "Early")
        while bench.lab.process is None or bench.lab.process.process is None:
            time.sleep(0.01)
        child = bench.lab.process.process
        first = threading.Thread(target=bench.lab.close)
        first.start()
        while not bench.lab.closed:
            time.sleep(0.001)
        self.assertTrue(bench.lab.close())  # a second caller may not return before the worker has gone
        self.assertIsNotNone(child.poll())
        first.join(30)
        self.assertTrue(job.join(30))
        self.assertIn(job.progress.state, ("failed", "stopped"))
        self.assertEqual(bench.lab.registry.policies(), [])

    def test_the_default_state_folder_is_not_too_deep(self):
        """SLAI's checkpoint paths once passed the 260 characters that Windows allows."""
        name = "a" * 64 + "-lab"
        parent = self.base.resolve() / ("b" * max(1, 130 - len(str(self.base)) - len(name)))
        parent.mkdir()
        # Runs after the worker has gone. The ordinary cleanup cannot reach these paths on Windows.
        self.addCleanup(lambda: shutil.rmtree(host.long_path(parent)))
        bench = self.bench(state=f"{parent.name}/{name}")
        job = bench.lab.train(small(1, 2, 0, 2), "Deep")
        self.assertTrue(job.join(120))
        self.assertEqual(job.progress.state, "finished", job.progress.message)
        policy = bench.lab.policy(job.model, bench.lab.registry.policy(job.model).best.checkpoint.version)
        policy.stop()

    def test_the_worker_can_print_any_character(self):
        """SLAI prints check marks. On Windows its output once used a code page without them."""
        host.private_directory(self.base / "state")
        code = "import sys; print('\\u2714'); raise SystemExit(sys.stdout.encoding != 'utf-8' or not sys.flags.isolated)"
        done = subprocess.run([os.environ["SLAI_WORKER_PYTHON"], *host.ISOLATED, "-c", code],
                              env=host.worker_environment(self.base / "state"), stdout=subprocess.DEVNULL)
        self.assertEqual(done.returncode, 0)

    def test_a_full_disk_stops_the_job_without_a_half_record(self):
        bench = self.bench()
        with mock.patch("slai_engine.projects.records.atomic_write", side_effect=OSError(28, "No space left")):
            job = bench.lab.train(small(2, 4, 1, 2), "Full")
            self.assertTrue(job.join(90))
        self.assertEqual(job.progress.state, "failed")
        self.assertEqual(bench.lab.registry.policies(), [])


@unittest.skipUnless(READY and not LEARNS, "for a worker environment without training packages")
class WithoutPackages(unittest.TestCase):
    def test_the_reason_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            bench = Bench(tmp)
            try:
                job = bench.lab.train(small(), "No packages")
                self.assertTrue(job.join(60))
                self.assertEqual(job.progress.state, "failed")
                self.assertIn("missing in the worker environment", bench.lab.why("learning.train"))
                study = bench.lab.experiment(ExperimentSpec(kind="compare", parameters=BALL, episodes=4,
                                                            controllers=("reference",)), "Still works")
                self.assertTrue(study.join(60))
                self.assertEqual(study.status.state, "finished", study.status.message)
            finally:
                bench.close()


if __name__ == "__main__":
    unittest.main()
