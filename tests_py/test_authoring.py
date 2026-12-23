"""User-defined environments in the real window: made, edited, played, measured and trained."""

import unittest
from unittest import mock

import numpy as np

import test_studio
from test_training import LEARNS

if test_studio.test_editor.TOOLKIT:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QFileDialog, QMessageBox, QScrollArea

    from slai_engine.domain.contracts.asset import Remove
    from slai_engine.domain.contracts.environment import task_key
    from slai_engine.editor.panels.fields import Section

LEFT = Qt.MouseButton.LeftButton if test_studio.test_editor.TOOLKIT else None


class AuthoringCase(test_studio.StudioCase):
    """The test cell, opened from the project template."""

    def setUp(self):
        from slai_engine.assets import library

        with mock.patch.object(test_studio, "studio_files", lambda: library.template("test-cell")):
            super().setUp()
        self.w.until(lambda: self.w.session.asset is not None)
        self.w.settle(True)
        self.panel = self.w.shell.lesson.environment

    def ready(self):
        s = self.w.studio
        self.w.until(lambda: s.unplayable() is None and s.recording is not None
                     and s.recording.parameters == s.current)

    def make(self):
        self.workspace("training")
        self.click(self.panel.create)
        self.w.until(lambda: self.w.studio.task in self.w.studio.bench.rows)
        self.ready()
        return self.w.studio.task

    def click(self, button):
        self.w.front()
        self.assertTrue(button.isEnabled(), button.text())
        button.click()
        self.w.spin()

    def pick(self, choice, text):
        """Choose an entry the way an operator does."""
        i = next(i for i in range(choice.count()) if choice.itemText(i).lower().startswith(text.lower()))
        choice.setCurrentIndex(i)
        choice.activated.emit(i)
        self.w.spin()


class Editing(AuthoringCase):
    def test_from_scene_to_round(self):
        w, s, p = self.w, self.w.studio, self.panel
        name = self.make()
        first = s.current.environment
        self.shot("training")
        self.assertEqual(p.goal.currentData(), "joint")
        self.assertIsNotNone(w.shell.stage.view.mounts, "the authored geometry is drawn, not the colliders")
        self.assertGreater(self.pixels().std(), 5)
        # The goal becomes a target for the hand.
        self.pick(p.goal, "Bring a point")
        self.pick(p.target, "Palm")
        for box, value in zip(p.center.boxes, (0.9, 0.0, 1.1)):
            self.number(box, value)
        for box, value in zip(p.half.boxes, (0.6, 0.3, 0.6)):
            self.number(box, value)
        self.number(p.clear_, 0.2)
        self.number(p.tolerance, 0.08)
        self.ready()
        d = s.bench.rows[name]
        self.assertEqual((d.goal.kind, d.goal.center, d.goal.reachable), ("reach", (0.9, 0.0, 1.1), True))
        self.assertNotEqual(s.current.environment, first)
        self.assertEqual(s.current.tolerance, 0.08)
        for w_ in p.parts.findChildren(Section):
            w_.set_open(True)
        w.spin(0.1)
        area = w.shell.lesson.findChild(QScrollArea)
        self.assertLessEqual(area.widget().minimumSizeHint().width(), area.viewport().width(), "nothing is cut off")
        # The fingers do not matter here, so no motor drives them.
        for finger in ("Finger Left", "Finger Right"):
            self.pick(p.joints, finger)
            p.motor.click()
            w.spin()
        self.ready()
        self.assertEqual(len(s.environment.actions), 7)
        self.click(p.try_)
        w.until(lambda: s.bench.checks.get(s.current.environment))
        good, luck = s.bench.checks[s.current.environment][1]
        self.assertGreater(good.success, luck.success + 0.5)
        self.shot("checked")
        # Play it with the keys that were suggested.
        self.workspace("game")
        boxes = w.shell.match.boxes
        key = boxes[next(a for a in boxes if a.endswith(".up"))].text()
        w.trigger("round")
        now = s.round
        w.until(lambda: now.view is not None and now.state == "running")
        still = self.pixels()
        view = w.shell.stage.view
        w.front()
        view.setFocus()
        QTest.keyPress(view, getattr(Qt.Key, f"Key_{key}"))
        w.until(lambda: now.view.decisions > 8)
        QTest.keyRelease(view, getattr(Qt.Key, f"Key_{key}"))
        self.assertGreater(np.abs(self.pixels() - still).max(), 40, "the arm moved on screen")
        self.shot("game")
        w.until(lambda: now.state == "finished")
        w.until(lambda: s.rounds)
        self.assertEqual(w.shell.rounds.list.topLevelItem(0).text(0), d.name)
        self.assertEqual(s.rounds[0].parameters.environment, s.current.environment)
        self.assertEqual(self.errors(), [])

    def test_other_joints_can_follow_a_clip(self):
        w, s, p = self.w, self.w.studio, self.panel
        name = self.make()
        clip = w.session.info.rig.clips[0]
        self.pick(p.joints, "Wrist")
        p.motor.click()
        w.spin()
        self.pick(p.clip, f"Repeat {clip.name}")
        self.ready()
        self.assertEqual(s.bench.rows[name].clip, clip.id)
        self.assertEqual(len(s.bench.kinds[name].plan.compiled.follow), 1)
        self.shot("clip")
        self.pick(p.clip, "Swing freely")
        self.ready()
        self.assertEqual(s.bench.kinds[name].plan.compiled.follow, ())
        self.assertEqual(self.errors(), [])

    def test_mistakes_are_explained(self):
        w, s, p = self.w, self.w.studio, self.panel
        name = self.make()
        self.number(p.upper, 500)  # beyond the limit of the joint
        w.until(lambda: name in s.bench.problems)
        self.assertIn("goal range", p.state.text())
        self.assertIsNone(s.current)
        for workspace, start in (("training", "train"), ("game", "round"), ("experiment", "trial")):
            self.workspace(workspace)
            self.assertFalse(w.shell.actions_[start].isEnabled())
        self.workspace("training")
        self.number(p.upper, 60)
        self.ready()
        self.pick(p.goal, "Last until")
        self.ready()
        self.assertEqual(len(s.bench.rows[name].rules), 1)
        self.click(p.drop_rule)
        self.assertEqual(len(s.bench.rows[name].rules), 1, "a goal to last needs a rule")
        self.assertTrue(any("needs a rule" in e for e in self.errors()))
        w.notes.clear()

    def test_a_game_with_stages(self):
        w, s, p = self.w, self.w.studio, self.panel
        name = self.make()
        self.pick(p.goal, "Make events")
        self.pick(p.event_object, "Palm")
        for box, value in zip(p.event_center.boxes, (0.75, 0.0, 1.5)):
            self.number(box, value)
        self.number(p.event_half.boxes[1], 0.4)
        self.pick(p.event_ends, "The episode goes on")  # refused: something has to win
        self.assertTrue(any("needs an event that wins" in e for e in self.errors()))
        w.notes.clear()
        self.pick(p.add_event, "Object enters")
        self.assertEqual(w.shell.notice.text(), "Environment: change saved.", "the mistake is no longer on show")
        self.pick(p.event_object, "Palm")
        for box, value in zip(p.event_center.boxes, (1.15, 0.0, 0.9)):
            self.number(box, value)
        self.number(p.event_half.boxes[1], 0.4)
        self.pick(p.event_after, "Finish")
        self.pick(p.event_ends, "The episode is won")
        p.events.setCurrentItem(p.events.topLevelItem(0))
        self.pick(p.event_ends, "The episode goes on")
        p.event_name.setText("Lift")
        p.event_name.editingFinished.emit()
        self.pick(p.add_event, "Two objects")
        self.pick(p.event_other, "Crate")
        self.pick(p.event_ends, "The episode is lost")
        self.ready()
        d = s.bench.rows[name]
        self.assertEqual([(e.name, e.when.kind, e.after, e.ends) for e in d.events],
                         [("Lift", "zone", None, ""), ("Event 2", "zone", 0, "won"), ("Event 3", "touch", None, "lost")])
        self.shot("stages")
        self.workspace("game")
        self.pick(w.shell.match.driver, "Reference")
        w.trigger("round")
        now = s.round
        w.until(lambda: now.view is not None and now.view.measures["event.1"])
        self.assertIn("Lift", w.shell.stage.caption.text())
        self.shot("stages-game")
        w.until(lambda: now.state == "finished")
        self.assertEqual(now.view.outcome, "won")
        self.assertEqual(self.errors(), [])

    def test_a_project_opens_as_a_game(self):
        """`sengine editor --project … --play NAME` ends in a running round that a person controls."""
        w = self.w
        name = self.make()
        title = w.studio.bench.rows[name].name
        root = w.session.project.root
        w.session.close_project()
        w.settle(True)
        self.assertTrue(w.session.open_project(root))
        w.shell.play_environment(title)
        w.until(lambda: w.studio.round is not None and w.studio.round.view is not None)
        self.assertEqual((w.shell.workspace.name, w.studio.round.driver, w.studio.task), ("game", "player", name))
        self.assertTrue(w.shell.stage.view.hasFocus())
        w.shell.play_environment("Something else")
        self.assertIn("Play", w.shell.notice.text())
        self.assertEqual(self.errors(), [])

    def test_scene_edits_reach_the_task(self):
        w, s = self.w, self.w.studio
        name = self.make()
        before = s.current
        s.bind(s.bindings().model_copy(update={"keys": s.bindings().keys[:2]}))
        self.number(w.shell.lesson.findChild(test_studio.TaskSection).boxes["mass"], 1.5)
        w.session.edit("Delete", (Remove(op="remove", id=w.named("Crate").id),))
        w.settle(True)
        w.until(lambda: s.current is not None and s.current.environment != before.environment)
        self.ready()
        self.assertEqual(s.current.mass, 1.5, "tuned physics stay")
        self.assertEqual(len(s.bindings().keys), 2, "keys stay")
        # Another session finds the same environment.
        root = w.session.project.root
        w.session.open_project(root)
        w.until(lambda: s.lab is not None and name in s.bench.rows)
        s.choose(name)
        self.ready()
        self.assertEqual(self.errors(), [])

    def test_duplicate_and_remove(self):
        w, s, p = self.w, self.w.studio, self.panel
        name = self.make()
        self.click(p.copy)
        w.until(lambda: s.task != name)
        self.ready()
        self.assertEqual(len(s.bench.rows), 2)
        with mock.patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.click(p.delete)
        self.assertEqual((s.task, set(s.bench.rows)), ("arm-reach", {name}))
        self.assertTrue(p.parts.isHidden())
        self.assertEqual(self.errors(), [])


@unittest.skipUnless(LEARNS, "needs the SLAI worker environment with its training packages")
class Learning(AuthoringCase):
    def test_train_compare_and_deploy(self):
        w, s = self.w, self.w.studio
        self.make()
        self.click(w.shell.lesson.allow)
        w.until(lambda: s.allowed)
        for name, value in (("updates", 3), ("lanes", 8), ("evaluate_every", 3), ("evaluation_episodes", 4)):
            self.number(w.shell.lesson.boxes["budget", name], value)
        w.trigger("train")
        w.until(lambda: s.trainer is not None and s.trainer.progress.state == "finished", 100)
        w.until(lambda: s.usable())
        policy = s.usable()[0]
        self.assertEqual(task_key(policy.latest.spec.parameters), task_key(s.current))
        w.until(lambda: s.recording.score is not None)
        self.shot("trained")
        # The policy acts in the authored scene.
        self.workspace("game")
        self.pick(w.shell.match.driver, policy.name)
        w.trigger("round")
        now = s.round
        w.until(lambda: now.state == "finished", 60)
        self.assertEqual(now.view.played.driver, "policy")
        # And is measured against the others.
        self.workspace("experiment")
        w.shell.trial.controllers["policy"].setChecked(True)
        w.shell.trial.refresh()
        self.number(w.shell.trial.episodes, 4)
        w.trigger("trial")
        w.until(lambda: s.experiments, 60)
        self.assertEqual({g.controller for g in s.experiments[0].groups}, {"policy", "reference", "random"})
        self.assertTrue(s.experiments[0].verified)
        self.shot("experiment")
        # A later edit leaves the measured version available.
        old = s.current.environment
        self.workspace("training")
        self.number(self.panel.dwell, 5)
        self.ready()
        self.assertEqual(s.usable(), [])
        self.assertIn(old, [name for _, name in s.tasks()])
        s.choose(old)
        self.assertEqual([p.model for p in s.usable()], [policy.model])
        self.assertEqual(self.errors(), [])

    def test_repeat_move_and_clean_up(self):
        """Independent runs are summarised, and what they produce travels through files."""
        w, s = self.w, self.w.studio
        self.make()
        self.click(w.shell.lesson.allow)
        w.until(lambda: s.allowed)
        for name, value in (("updates", 2), ("lanes", 8), ("evaluate_every", 1), ("evaluation_episodes", 4)):
            self.number(w.shell.lesson.boxes["budget", name], value)
        self.number(w.shell.lesson.repeats, 2)
        w.trigger("train")
        w.until(lambda: s.series.result, 100)
        w.until(lambda: len(s.usable()) == 2)
        self.assertIn("2 runs from different seeds", w.shell.learning.line.text())
        self.assertEqual({p.latest.spec.learner.seed for p in s.usable()}, {1, 2})
        self.shot("repeats")
        policy = w.shell.policies.policy
        out = w.base / "policy.json"
        with mock.patch.object(QFileDialog, "getSaveFileName", return_value=(str(out), "")):
            w.trigger("export")
        w.until(out.exists)
        with mock.patch.object(QFileDialog, "getOpenFileName", return_value=(str(out), "")):
            w.trigger("bring")
        w.until(lambda: len(s.usable()) == 3)
        new = next(p for p in s.usable() if p.latest.origin)
        self.assertEqual(new.latest.origin.model, policy.model)
        self.assertTrue(any("8 of 8 episodes repeated exactly" in t for _, t in w.notes), w.notes)
        # Old versions go, the best and the newest stay.
        w.shell.policies.which.chosen.emit(policy.model)
        versions = len(policy.versions)
        self.assertGreater(versions, 1)
        with mock.patch("slai_engine.editor.panels.training.KEEP", 1), \
                mock.patch.object(QMessageBox, "exec"), \
                mock.patch.object(QMessageBox, "clickedButton", lambda box: next(
                    b for b in box.buttons() if b.text() == "Delete")):
            w.shell.policies._buttons()
            self.click(w.shell.policies.clean)
            w.until(lambda: any(t.startswith(("Deleted", "No version")) for _, t in w.notes))
        w.spin(0.3)
        left = next(p for p in s.policies if p.model == policy.model)
        self.assertIn(policy.best.checkpoint.version, [v.checkpoint.version for v in left.versions])
        self.assertLessEqual(len(left.versions), 2)
        # The same with an experiment.
        self.workspace("experiment")
        self.number(w.shell.trial.episodes, 4)
        w.trigger("trial")
        w.until(lambda: s.experiments, 60)
        table, package = w.base / "numbers.csv", w.base / "evidence.json"
        for path in (table, package):
            with mock.patch.object(QFileDialog, "getSaveFileName", return_value=(str(path), "")):
                w.trigger("export")
            w.until(path.exists)
        self.assertEqual(len(table.read_text().splitlines()), 1 + s.experiments[0].episodes)
        self.click(w.shell.findings.again)
        w.until(lambda: "repeated exactly" in w.shell.findings.verdict.text())
        self.assertEqual(self.errors(), [])
        with mock.patch.object(QFileDialog, "getOpenFileName", return_value=(str(package), "")):
            w.trigger("bring")  # it is in the project already
        w.until(self.errors)
        self.assertIn("Import", self.errors()[0])


if __name__ == "__main__":
    unittest.main()
