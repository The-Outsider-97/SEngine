"""E05: a bounded chain of skills on a moving arm, and every way in which it has to stop."""

import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

from slai_engine.assets import library
from slai_engine.domain.contracts.asset import Add, Animate, Body, Collider, Component, Rename
from slai_engine.domain.contracts.authored import (
    Definition, Event, EventsGoal, Motor, Passive, Range, Start, Zone,
)
from slai_engine.domain.contracts.rig import Joint, Rig
from slai_engine.domain.contracts.training import HELD_OUT_SEEDS, Budget, Learner, TrainingSpec
from slai_engine.experiments.skills import Chain, Skill, unchanged
from slai_engine.projects.environments import Environments
from slai_engine.simulation.tasks import make
from slai_engine.training.dataset import drive, chooser, repeat
from slai_engine.utils.engine_errors import EngineError

from test_authored import WORKER, SceneCase, at
from test_training import LEARNS, Bench

RAISED, STILL, CALM = 0.9, 0.08, 0.3
TARGET = 1.55, 0.0, 1.25


def moving_arm(documents):
    """A two-part arm on a rail carriage, with a load that swings below it and that nothing drives."""
    ids = {n: uuid4() for n in ("Rail", "Carriage", "Base", "Shoulder", "Upper", "Elbow", "Lower", "Hook", "Load")}

    def solid(mass):
        return Component(body=Body(mass=mass), collider=Collider(type="box"))

    def box(name, parent, size, place, mass):
        return Add(op="add", id=ids[name], name=name, parent=ids.get(parent), shape="box", size=size, transform=at(*place),
                   component=solid(mass) if mass else Component(collider=Collider(type="box")))

    def group(name, parent, place):
        return Add(op="add", id=ids[name], name=name, parent=ids.get(parent), shape="group", transform=at(*place))

    handle = documents.copy(library.read("templates/empty.sgeo"), "Moving arm", approved=True)
    joints = [("Carriage", "prismatic", (1.0, 0.0, 0.0), 1.5), ("Shoulder", "revolute", (0.0, 1.0, 0.0), 1.6),
              ("Elbow", "revolute", (0.0, 1.0, 0.0), 2.2), ("Hook", "revolute", (0.0, 1.0, 0.0), 1.2)]
    changes = [
        box("Rail", None, (4.0, 0.1, 0.1), (0, 0, 0.7), 0), group("Carriage", None, (0, 0, 0.85)),
        box("Base", "Carriage", (0.3, 0.3, 0.16), (0, 0, 0), 5.0), group("Shoulder", "Carriage", (0, 0, 0.12)),
        box("Upper", "Shoulder", (0.08, 0.08, 0.5), (0, 0, 0.25), 1.0), group("Elbow", "Shoulder", (0, 0, 0.5)),
        box("Lower", "Elbow", (0.07, 0.07, 0.4), (0, 0, 0.2), 0.6), group("Hook", "Carriage", (0, 0.35, -0.1)),
        box("Load", "Hook", (0.1, 0.1, 0.1), (0, 0, -0.4), 0.8),
        Animate(op="animate", value=Rig(joints=tuple(
            Joint(object=ids[n], kind=k, axis=a, lower=-most, upper=most) for n, k, a, most in joints)))]
    return documents.edit(handle, changes, approved=True), ids


def tour(document, ids, **values):
    """Drive to the station, raise the arm there, then bring the hand to the target. The load may not swing far."""
    return Definition(**{**dict(
        id=uuid4(), name="Tour", document=document, goal=EventsGoal(),
        motors=(Motor(joint=ids["Carriage"], step=0.08, effort=200.0, bandwidth=8.0, lead=0.3),
                Motor(joint=ids["Shoulder"], step=0.1, effort=60.0, lead=0.3),
                Motor(joint=ids["Elbow"], step=0.1, effort=30.0, lead=0.3)),
        events=(Event(name="At the station", when=Range(joint=ids["Carriage"], lower=0.9, upper=1.1)),
                Event(name="Raised", when=Range(joint=ids["Shoulder"], lower=RAISED - 0.1, upper=RAISED + 0.1), after=0),
                Event(name="At the target", when=Zone(object=ids["Lower"], center=TARGET, half=(0.12, 0.3, 0.12)), after=1,
                      ends="won", reward=2.0)),
        rules=(Range(joint=ids["Hook"], lower=-1.0, upper=1.0),), watch=(ids["Hook"],),
        passive=(Passive(joint=ids["Hook"], damping=0.3),), start=Start(joints=0.15), damping=0.05,
        horizon=160), **values})


def chain(drive="reference", decisions=60):
    """Navigate, stabilize, actuate, reach."""
    return (Skill("navigate", drive, decisions, until=0),
            Skill("stabilize", "hold", decisions, still=STILL, needs=(0,)),
            Skill("actuate", drive, decisions, until=1, needs=(0,), calm=CALM),
            Skill("reach", drive, decisions, until=2, needs=(0, 1)))


@unittest.skipUnless(WORKER, "requires installed worker")
class Skills(SceneCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.handle, cls.parts = moving_arm(cls.d)
        cls.scene = cls.d.compile(cls.handle)[0]

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.environments = Environments(Path(folder.name))  # a task lives as long as its store
        self.compiled = self.environments.freeze(self.scene, tour(self.scene.info.document, self.parts))
        self.parameters = self.compiled.parameters()

    def test_a_chain_finishes_and_repeats(self):
        for seed in HELD_OUT_SEEDS[:4]:
            out = Chain(self.parameters, seed, chain()).run()
            self.assertEqual((out.reason, out.success), ("won", True), out.parts)
            self.assertEqual([p.skill for p in out.parts], ["navigate", "stabilize", "actuate", "reach"])
            self.assertEqual(sum(p.decisions for p in out.parts), len(out.actions))
            self.assertEqual(repeat(self.parameters, seed, out.actions), out.score)
            self.assertTrue(any(p.decisions and p.skill == "stabilize" for p in out.parts))

    def test_one_skill_alone_is_the_flat_controller(self):
        task = make(self.parameters)
        task.reset(9)
        flat = drive(task, chooser("reference", 9))
        out = Chain(self.parameters, 9, [Skill("all", "reference", 200)]).run()
        self.assertEqual((out.score, out.actions), flat)

    def test_an_unreachable_goal_ends(self):
        skills = (Skill("navigate", "hold", 7, until=0), *chain()[1:])
        out = Chain(self.parameters, 5, skills).run()
        self.assertEqual((out.reason, out.success, out.score), ("unreachable", False, None))
        self.assertEqual([p.decisions for p in out.parts], [7])

    def test_a_bad_hand_over_ends(self):
        first, _, actuate, reach = chain()
        out = Chain(self.parameters, 5, (Skill("raise", "reference", 9, until=1, needs=(0,)),)).run()
        self.assertEqual((out.reason, out.actions), ("hand-off", ()))
        hurried = Skill("actuate", "reference", 60, until=1, needs=(0,), calm=1e-6)
        out = Chain(self.parameters, 5, (first, hurried, reach)).run()
        self.assertEqual((out.reason, len(out.parts), out.parts[1].decisions), ("hand-off", 2, 0))

    def test_a_stop_and_a_changed_scene_end_it_before_the_next_action(self):
        for words, name in ((dict(stopped=lambda: len(seen) > 5), "cancelled"), (dict(current=lambda: len(seen) <= 5), "changed")):
            seen = []
            play = Chain(self.parameters, 5, chain(), **words)
            play.task.watch = lambda task: None if seen and seen[-1] == task.decisions else seen.append(task.decisions)
            out = play.run()
            self.assertEqual((out.reason, len(out.actions)), (name, 6))

    def test_the_scene_of_the_project_is_what_counts(self):
        project = self.d.project
        self.assertTrue(unchanged(project, self.compiled))
        self.d.edit(self.handle, [Rename(op="rename", id=self.parts["Load"], value="Weight")], approved=True)
        try:
            out = Chain(self.parameters, 5, chain(), current=lambda: unchanged(project, self.compiled)).run()
            self.assertEqual((out.reason, out.actions), ("changed", ()))
        finally:
            type(self).handle, type(self).parts = moving_arm(self.d)
            type(self).scene = self.d.compile(self.handle)[0]

    def test_what_a_chain_may_not_be(self):
        for skills in ((), (Skill("fly", "policy", 5),), (Skill("x", "hold", 5, until=3),), (Skill("x", "hold", 5, needs=(9,)),)):
            with self.assertRaises(EngineError):
                Chain(self.parameters, 5, skills)
        with self.assertRaises(EngineError):
            Skill("x", "hold", 0)


@unittest.skipUnless(LEARNS, "needs the SLAI worker environment with its training packages")
class Learned(SceneCase):
    """The same with a policy of SLAI's Learning Agent in charge of a part."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.bench = Bench(tmp.name)
        cls.addClassCleanup(cls.bench.close)
        cls.lab = cls.bench.lab
        handle, parts = moving_arm(cls.d)
        asset = cls.d.compile(handle)[0]
        cls.parameters = cls.lab.environments.freeze(asset, tour(asset.info.document, parts)).parameters()
        spec = TrainingSpec(parameters=cls.parameters, learner=Learner(), budget=Budget(
            updates=2, lanes=4, evaluate_every=1, evaluation_episodes=2))
        job = cls.lab.train(spec, "Tour")
        assert job.join(120) and job.progress.state == "finished", job.progress.message
        cls.best = cls.lab.registry.policy(job.model).best

    def session(self):
        job = self.lab.policy(self.best.model, self.best.checkpoint.version)
        self.addCleanup(self.close, job)
        return job

    def close(self, job):
        try:
            job.stop()
        except EngineError:
            pass  # a test took its permission away

    def test_a_policy_takes_over_and_gives_back(self):
        job = self.session()
        first, *rest = chain()
        for _ in range(2):  # the worker keeps nothing of the first round
            out = Chain(self.parameters, 5, (first, Skill("try", "policy", 4), *rest), job).run()
            self.assertEqual((out.reason, [p.ended for p in out.parts]), ("unreachable", ["done", "unreachable"]))
            self.assertEqual(out.parts[1].decisions, 4)
        out = Chain(self.parameters, 5, (Skill("all", "policy", 200),), job).run()
        self.assertEqual((out.reason, out.parts[0].ended), (out.score.outcome,) * 2)
        self.assertEqual(job.policy.parameter_hash, self.best.checkpoint.policy.parameter_hash)  # nothing was learned

    def test_a_withdrawn_permission_moves_nothing(self):
        job = self.session()
        play = Chain(self.parameters, 5, (Skill("all", "policy", 200),), job)
        job.grant = job.grant[:-4] + ("AAAA" if job.grant[-4:] != "AAAA" else "BBBB")
        out = play.run()
        self.assertEqual((out.reason, out.actions, out.score), ("denied", (), None))

    def test_an_answer_for_another_moment_moves_nothing(self):
        job = self.session()
        play = Chain(self.parameters, 5, (Skill("all", "policy", 200),), job)
        step = job.step

        def late(lanes):
            reply = step(lanes)
            if play.task.decisions == 3:
                old = reply.choices[0]
                return reply.model_copy(update={"choices": (old.model_copy(update={"at": old.at.model_copy(
                    update={"tick": old.at.tick - 1})}),)})
            return reply

        job.step = late
        out = play.run()
        self.assertEqual((out.reason, len(out.actions)), ("stale", 3))


if __name__ == "__main__":
    unittest.main()
