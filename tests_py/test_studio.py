"""The Training, Game and Experiment workspaces in the real window, with mouse and keyboard."""

import unittest
from unittest import mock

import numpy as np

import test_editor
from test_training import LEARNS

if test_editor.TOOLKIT:
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QMessageBox

    from slai_engine.domain.contracts.training import FIXED_SEEDS
    from slai_engine.editor.panels.task_form import TaskSection
    from slai_engine.rigging.animation import Player
    from slai_engine.simulation.tasks import Reach


class StudioCase(test_editor.EditorCase):
    files = ()

    def setUp(self):
        super().setUp()
        w = self.w
        w.session.create_project(w.base / "Lab", studio_files())
        w.until(lambda: w.session.project is not None and w.studio.recording is not None)
        w.settle(True)

    def tearDown(self):
        self.w.studio.end_round()

    def number(self, box, value):
        """Type a value the way an operator does."""
        self.w.front()
        box.setFocus()
        box.selectAll()
        QTest.keyClicks(box, str(value))
        QTest.keyClick(box, Qt.Key.Key_Return)
        self.w.spin()

    def workspace(self, name):
        self.w.front()
        QTest.mouseClick(self.w.shell.tabs[name], Qt.MouseButton.LeftButton)
        self.w.spin(0.1)
        self.assertIs(self.w.shell.workspace.name, name)

    def pixels(self):
        """What the task view shows, as an array."""
        image = self.w.shell.stage.view.grabFramebuffer()
        return np.frombuffer(image.constBits(), "u1").reshape(image.height(), -1, 4)[..., :3].astype(int)


def studio_files():
    from slai_engine.assets import library

    return library.template("empty")


class Offline(StudioCase):
    connected = False

    def test_play_with_keys(self):
        w, s = self.w, self.w.studio
        self.workspace("game")
        self.assertGreater(self.pixels().std(), 5, "the task is drawn")
        tool = w.view.tool
        w.trigger("round")
        now = s.round
        w.until(lambda: now.view is not None)
        still = self.pixels()
        view = w.shell.stage.view
        w.front()
        view.setFocus()
        QTest.keyPress(view, Qt.Key.Key_W)
        w.until(lambda: now.view.measures["elbow.angle"] > 0.2)
        QTest.keyRelease(view, Qt.Key.Key_W)
        self.assertEqual(now.held, [])
        self.assertEqual(w.view.tool, tool, "W belongs to the round, not to the Move tool")
        w.key(Qt.Key.Key_Space, widget=view)
        self.assertEqual(now.state, "paused")
        w.spin(0.2)
        before = now.view.decisions
        w.spin(0.3)
        self.assertEqual(now.view.decisions, before)
        self.assertGreater(np.abs(self.pixels() - still).max(), 40, "the arm moved on screen")
        self.assertFalse(w.shell.actions_["advise"].isEnabled(), "advice needs a worker")
        w.key(Qt.Key.Key_Space, widget=view)
        w.until(lambda: now.state == "finished")
        w.until(lambda: s.rounds)
        self.assertEqual(s.rounds[0], now.view.played)
        self.assertEqual(w.shell.rounds.list.topLevelItemCount(), 1)
        w.shell.rounds.list.setCurrentItem(w.shell.rounds.list.topLevelItem(0))
        QTest.mouseClick(w.shell.rounds.again, Qt.MouseButton.LeftButton)
        w.until(lambda: s.recording.score == now.view.played.score)
        self.assertIsNone(s.round)

    def test_keys_can_be_changed(self):
        w, s = self.w, self.w.studio
        self.workspace("game")
        box = w.shell.match.boxes["elbow.up"]
        w.key(Qt.Key.Key_I, widget=box)
        self.assertEqual(box.text(), "I")
        w.key(Qt.Key.Key_Q, widget=box)  # Q leaves the shoulder
        self.assertEqual((box.text(), w.shell.match.boxes["shoulder.up"].text()), ("Q", ""))
        root = w.session.project.root
        w.session.open_project(root)
        w.until(lambda: s.lab is not None and s.recording is not None)
        self.assertEqual([b.key for b in s.bindings("arm-reach").keys if b.action == "elbow.up"], ["Q"])
        QTest.mouseClick(w.shell.match.reset, Qt.MouseButton.LeftButton)
        self.assertEqual(w.shell.match.boxes["elbow.up"].text(), "W")

    def test_task_settings_are_shared(self):
        w, s = self.w, self.w.studio
        self.workspace("game")
        form = w.shell.match.findChild(TaskSection)
        self.number(form.boxes["tolerance"], 0.12)
        self.assertEqual(s.current.tolerance, 0.12)
        w.until(lambda: s.recording.parameters.tolerance == 0.12)
        self.workspace("experiment")
        other = w.shell.trial.findChild(TaskSection)
        self.assertEqual(other.boxes["tolerance"].value(), 0.12)
        s.choose("drop-target")
        w.spin()
        self.assertEqual(set(other.boxes), {"tolerance", "gravity", "force", "horizon"})

    def test_what_is_missing_is_said(self):
        w = self.w
        self.workspace("training")
        w.shell.lesson.allow.click()
        self.assertIn("not configured", w.shell.lesson.why.text())
        self.assertFalse(w.shell.actions_["train"].isEnabled())
        self.workspace("experiment")
        self.assertIn("not configured", w.shell.trial.why.text())
        self.assertFalse(w.shell.actions_["trial"].isEnabled())

    def test_camera(self):
        w = self.w
        self.workspace("training")
        view = w.shell.stage.view
        start = view.camera
        middle = view.rect().center()
        w.drag(middle, middle + QPoint(80, 20), widget=view)
        self.assertNotEqual(view.camera.yaw, start.yaw)
        w.key(Qt.Key.Key_Home, widget=view)
        self.assertEqual(view.camera, start)

    def test_no_invalid_colours(self):
        """A light in line with the camera once left black pixels on the floor."""
        w = self.w
        self.workspace("training")
        view = w.shell.stage.view
        w.until(lambda: view.loaded is not None)
        for turn in (0, 0.03):
            view.camera = view.camera.orbit(turn, 0)
            w.spin()
            image = view.grabFramebuffer()
            black = [(x, y) for x in range(image.width()) for y in range(image.height())
                     if image.pixel(x, y) & 0xFFFFFF == 0]
            self.assertEqual(black, [])


class Arm(test_editor.EditorCase):
    """The task's arm is the library's robot arm."""

    files = ("rigs/robot_arm.sgeo",)

    def test_same_geometry(self):
        info = self.w.session.info
        joints = {info_name(info, j.object): j for j in info.rig.joints if j.kind == "revolute"}
        names = [next(n for n in joints if key in n.lower()) for key in Reach.JOINTS]
        player = Player(info)
        for name, limit in zip(names, Reach.LIMITS):
            self.assertAlmostEqual(joints[name].upper, limit, places=6)
            self.assertAlmostEqual(joints[name].lower, -limit, places=6)
        rows = {o.id: i for i, o in enumerate(info.objects)}
        for angles in ((0, 0, 0), (0.4, -0.7, 0.9), (-0.6, 1.1, -0.5)):
            pose = player.evaluate(0.0, overrides={joints[n].object: a for n, a in zip(names, angles)})[0]
            at = [pose[rows[joints[n].object]][:3, 3] for n in names]
            elbow, wrist, _ = Reach.points(angles)
            base = at[0]
            np.testing.assert_allclose((at[1] - base)[[0, 2]], elbow - np.array(Reach.PIVOT), atol=1e-6)
            np.testing.assert_allclose((at[2] - base)[[0, 2]], wrist - np.array(Reach.PIVOT), atol=1e-6)


def info_name(info, oid):
    return next(o.name for o in info.objects if o.id == oid)


@unittest.skipUnless(LEARNS, "needs the SLAI worker environment with its training packages")
class Online(StudioCase):
    def train(self, updates=6, task="drop-target"):
        w, s = self.w, self.w.studio
        self.workspace("training")
        s.choose(task)
        if not s.allowed:
            self.assertFalse(w.shell.actions_["train"].isEnabled())
            w.shell.lesson.allow.click()
        boxes = w.shell.lesson.boxes
        for name, value in (("updates", updates), ("lanes", 8), ("evaluate_every", 3), ("evaluation_episodes", 6)):
            self.number(boxes["budget", name], value)
        w.trigger("train")
        return s.trainer

    def test_train_measure_and_play(self):
        w, s = self.w, self.w.studio
        job = self.train(150)
        w.until(lambda: len(job.progress.points) >= 4)
        w.trigger("train_pause")
        w.until(lambda: job.progress.state == "paused")
        self.assertEqual(w.shell.actions_["train_pause"].text(), "Resume")
        self.assertFalse(w.shell.lesson.allow.isEnabled())
        self.assertIn("Paused", w.shell.learning.line.text())
        w.until(lambda: s.recording.seed == FIXED_SEEDS[0] and "step 3" in s.recording.title)
        w.trigger("train_pause")
        first = job.progress.versions[0].version
        rows = w.shell.policies.list
        w.until(lambda: rows.topLevelItemCount() >= 2)
        item = rows.topLevelItem(rows.topLevelItemCount() - 1)
        rows.setCurrentItem(item)
        w.shell.policies.picked = first
        QTest.mouseClick(w.shell.policies.back, Qt.MouseButton.LeftButton)
        w.until(lambda: any(v.restored_from == first for p in s.policies for v in p.versions))
        w.trigger("train_stop")
        w.until(lambda: not job.active)
        self.assertEqual(job.progress.state, "stopped", job.progress.message)
        w.until(lambda: s.policies and s.policies[0].best)
        success = {x.name: x for x in w.shell.learning.success.series}
        self.assertEqual(success["While exploring"].ys, tuple(p.success for p in job.progress.points))
        self.assertIn("Held", " ".join(rows.headerItem().text(i) for i in range(4)))

        self.workspace("experiment")
        w.shell.trial.controllers["policy"].click()
        self.number(w.shell.trial.episodes, 5)
        w.key(Qt.Key.Key_F5, widget=w.shell)
        run = s.runner
        w.until(lambda: not run.active and s.experiments)
        self.assertEqual(run.status.state, "finished", run.status.message)
        table = w.shell.results.table
        self.assertEqual([table.topLevelItem(i).text(1) for i in range(3)], ["Policy", "Reference", "Random"])
        self.assertEqual([r[2] for r in w.shell.results.success.rows], [g.success for g in run.status.result.groups])
        QTest.mouseClick(w.shell.findings.again, Qt.MouseButton.LeftButton)
        w.until(lambda: "repeated exactly" in w.shell.findings.verdict.text())

        self.workspace("game")
        setup = w.shell.match
        setup.driver.setCurrentIndex(2)
        setup.driver.activated.emit(2)
        setup.speed.setCurrentIndex(0)
        setup.speed.activated.emit(0)
        w.trigger("round")
        now = s.round
        self.assertEqual(now.driver, "policy")
        w.until(lambda: now.state in ("finished", "failed"))
        self.assertEqual(now.state, "finished", now.message)
        self.assertEqual(now.view.counts["proposed"], now.view.counts["executed"])

    def test_the_policies_of_the_chosen_task_are_shown(self):
        w, s, panel = self.w, self.w.studio, self.w.shell.policies
        for n, task in enumerate(("drop-target", "arm-reach")):
            job = self.train(1, task)
            w.until(lambda: not job.active)
            w.until(lambda: len(s.policies) == n + 1)
        for task in ("drop-target", "arm-reach", "drop-target"):
            s.choose(task)
            w.spin()
            self.assertIn(panel.model, [p.model for p in s.usable()], task)
        # The operator may still look at another one.
        other = next(p for p in s.policies if p.model != panel.model)
        panel.which.chosen.emit(other.model)
        s.changed.emit()
        self.assertEqual(panel.model, other.model)
        self.assertEqual(self.errors(), [])

    def test_advice(self):
        w, s = self.w, self.w.studio
        self.workspace("game")
        w.trigger("round")
        now = s.round
        w.until(lambda: now.view is not None and now.view.decisions >= 2)
        w.trigger("advise")
        w.until(lambda: now.advice is not None or now.message)
        self.assertEqual(now.message, "")
        ranked = w.shell.scorecard.ranking
        self.assertEqual(ranked.topLevelItemCount(), sum(now.view.mask))
        self.assertEqual(ranked.topLevelItem(0).data(0, 0x0100), now.advice.action)
        before = now.view.decisions
        w.trigger("accept")
        w.until(lambda: now.view.advised == 1)
        self.assertEqual(now.view.decisions, before + 1)
        self.assertFalse(w.shell.actions_["accept"].isEnabled())
        w.trigger("round_stop")
        self.assertIsNone(s.round)

    def test_sweep(self):
        w, s = self.w, self.w.studio
        self.workspace("experiment")
        trial = w.shell.trial
        trial.kind.setCurrentIndex(1)
        trial.kind.activated.emit(1)
        trial.axis.setCurrentIndex(1)
        trial.axis.activated.emit(1)
        trial.list.setText("0, two")
        trial.list.textEdited.emit("0, two")
        w.trigger("trial")
        self.assertIsNone(s.runner)
        self.assertTrue(any("Experiment" in t for t in self.errors()))
        w.notes.clear()
        trial.list.setText("0, 10")
        trial.list.textEdited.emit("0, 10")
        self.number(trial.episodes, 4)
        w.trigger("trial")
        w.until(lambda: s.experiments)
        found = s.experiments[0]
        self.assertEqual([g.parameters.payload for g in found.groups], [0, 10, 0, 10])
        self.assertEqual(len(w.shell.results.reward_line.series), 2)
        self.assertTrue(w.shell.results.reward_line.isVisible())

    def test_closing_with_a_running_job_asks(self):
        w, s = self.w, self.w.studio
        job = self.train(150)
        w.until(lambda: len(job.progress.points) >= 1)
        with self.answer("Cancel"):
            self.assertFalse(w.shell.leave())
        self.assertTrue(job.active)
        with self.answer("Stop the job"):
            self.assertTrue(w.shell.leave())
        process = s.lab.process.process
        w.session.close_project()
        w.settle(True)
        self.assertFalse(job.active)
        self.assertIsNotNone(process.poll())
        self.assertIsNone(s.lab)

    def answer(self, text):
        """Press one button of the next question."""
        def press(box):
            box.show()
            next(b for b in box.buttons() if text in b.text().replace("&", "")).click()
            return 0

        return mock.patch.object(QMessageBox, "exec", press)


if __name__ == "__main__":
    unittest.main()
