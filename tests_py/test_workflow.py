"""One operator session from an empty project to a deployed policy, with the controls of the window."""

import unittest
from unittest import mock

import numpy as np

import test_authoring
from test_training import LEARNS

if test_authoring.test_studio.test_editor.TOOLKIT:
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QFileDialog, QScrollArea

    from slai_engine.editor.shell.dialogs import ProjectDialog
    from slai_engine.editor.workspaces import registry


class WorkflowCase(test_authoring.AuthoringCase):
    def setUp(self):
        test_authoring.test_studio.test_editor.EditorCase.setUp(self)

    def rename(self, name):
        w = self.w
        w.front()
        w.trigger("rename")
        QTest.keyClicks(QApplication.focusWidget(), name)
        w.key(Qt.Key.Key_Return)
        w.settle()

    def add(self, kind, name, position, scale=None, parent=None):
        w, p = self.w, self.w.shell.properties
        w.shell.outliner.add(kind)
        w.settle()
        self.rename(name)
        for box, value in zip(p.transform.position.boxes, position):
            self.number(box, value)
            w.settle()
        for box, value in zip(p.transform.scale.boxes, scale or ()):
            self.number(box, value)
            w.settle()
        if parent:
            w.shell.outliner.move(w.named(parent).id)
            w.settle()
        return w.named(name).id

    def reopen(self, root):
        self.finish()
        self.launch()
        self.w.front()
        self.assertTrue(self.w.session.open_project(root))
        self.w.until(lambda: self.w.session.asset is not None)
        self.w.settle(True)
        self.panel = self.w.shell.lesson.environment


@unittest.skipUnless(LEARNS, "needs the SLAI worker environment with its training packages")
class Workflow(WorkflowCase):
    def test_from_nothing_to_a_deployed_policy(self):
        w = self.w
        with mock.patch.object(ProjectDialog, "exec", lambda dialog: self.describe(dialog)):
            w.trigger("new")
        w.until(lambda: w.session.asset is not None)
        w.settle(True)
        root = w.session.project.root
        self.build()
        self.rig()
        self.simulate()
        w.trigger("save")
        w.settle(True)
        self.reopen(root)
        self.assertFalse(self.w.session.dirty)
        self.assertEqual(len(self.w.session.info.rig.joints), 2)
        self.train()
        self.use()
        self.recover(root)

    def describe(self, dialog):
        """Fill in the dialog for a new project."""
        dialog.name.setText("Crane")
        dialog.folder.text.setText(str(self.w.base))
        self.pick(dialog.template, "Empty")
        self.assertTrue(dialog.create.isEnabled(), dialog.problem.text())
        return 1

    def build(self):
        """Scene: primitives, the cursor, numbers, hierarchy, undo and a refused edit."""
        w, s, p = self.w, self.w.session, self.w.shell.properties
        self.add("box", "Base", (0, 0, 0.25))
        self.add("group", "Lift", (0, 0, 0.7))
        self.add("box", "Beam", (0.4, 0, 0.7), (1.6, 0.2, 0.2), "Lift")
        self.add("group", "Jib", (0.8, 0, 0.7), parent="Lift")
        self.add("box", "Hook", (1.1, 0, 0.7), (1.0, 0.16, 0.16), "Jib")
        self.assertEqual(w.named("Hook").parent, w.named("Jib").id)
        # The base is placed with the mouse, then taken back.
        w.trigger("home")
        QTest.mouseClick(w.view, Qt.MouseButton.LeftButton, pos=w.at((0.0, -0.25, 0.1)))
        w.spin()
        self.assertEqual(s.selection, (w.named("Base").id,))
        w.key(Qt.Key.Key_W)
        before = s.world_of(w.named("Base").id).copy()
        start = w.handle("x", "move")
        w.drag(start, start + QPoint(40, 4))
        w.settle()
        self.assertGreater(abs(s.world_of(w.named("Base").id) - before).max(), 0.02)
        w.trigger("undo")
        w.settle()
        np.testing.assert_allclose(s.world_of(w.named("Base").id), before, atol=1e-9)
        w.trigger("redo")
        w.settle()
        w.trigger("undo")
        w.settle()
        # An object cannot be its own parent. Nothing changes.
        revision = s.info.revision
        w.choose("Lift")
        w.shell.outliner.move(w.named("Hook").id)
        w.settle()
        self.assertEqual(s.info.revision, revision)
        self.assertIn("own branch", w.notes[-1][1])
        # The base stands still, the other solids weigh what they weigh.
        self.workspace("simulation")
        w.choose("Base")
        self.click(p.body_.dynamic)
        w.settle()
        for name in ("Beam", "Hook"):
            w.choose(name)
            self.click(p.body_.drop)
            w.settle()
            self.assertIsNone(w.named(name).component.body)
        self.shot("workflow-scene")

    def rig(self):
        """Rigging: joints, limits, a clip with keys, and the arm posed by its end."""
        w, s, p = self.w, self.w.session, self.w.shell.properties
        self.workspace("rigging")
        for name in ("Lift", "Jib"):
            w.choose(name)
            self.pick(p.joint.type, "Revolute")
            w.settle()
            self.pick(p.joint.axis, "Y")
            w.settle()
            self.number(p.limits.lower.boxes[1], -80)
            w.settle()
            self.number(p.limits.upper.boxes[1], 80)
            w.settle()
        self.assertEqual([round(np.degrees(j.upper)) for j in s.info.rig.joints], [80, 80])
        w.choose("Lift")
        self.click(p.clip.tools[0])
        w.settle()
        for time, angle in ((0.0, 0), (1.0, -30)):
            s.seek(time)
            w.trigger("key")
            w.settle()
            self.number(p.joint.value, angle)
            w.settle()
        self.assertEqual([k.time for k in s.clip.tracks[0].keys], [0.0, 1.0])
        s.seek(1.0)
        w.choose("Hook")
        w.view.frame(())
        w.trigger("move")
        w.trigger("reach")
        joints = {j.object: s.joint_value(j.object) for j in s.info.rig.joints}
        start = w.handle("z", "move")
        w.drag(start, start + QPoint(0, 30))
        w.settle()
        self.assertTrue(any(abs(s.joint_value(j) - v) > 0.02 for j, v in joints.items()), "the joints follow the hook")
        w.trigger("reach")
        self.shot("workflow-rig")

    def simulate(self):
        """Simulation: the joints are physical, a run is recorded, shown again and exported."""
        w, s = self.w, self.w.session
        self.workspace("simulation")
        self.pick(w.shell.scenario.kind, "Clip drives the motors")
        w.trigger("run")
        w.until(lambda: s.run is not None and s.run_tick > 60)
        self.shot("workflow-run")
        w.trigger("pause")
        w.trigger("step")
        s.scrub(10)
        self.assertIn("Replay", w.shell.banner.text())
        moved = np.ptp([s.run.joint(t, w.named("Lift").id)[0] for t in range(s.run.tick)])
        self.assertGreater(moved, 0.2, "the motor lifts the beam")
        out = w.base / "run.json"
        with mock.patch.object(QFileDialog, "getSaveFileName", return_value=(str(out), "")):
            w.trigger("export")
        w.until(out.exists)
        w.trigger("reset")
        w.trigger("stop")
        self.assertIsNone(s.run)

    def train(self):
        """Training: a task from this scene, checked, learned and replayed."""
        w, s, p = self.w, self.w.studio, self.panel
        name = self.make()
        self.pick(p.goal, "Bring a point")
        self.pick(p.target, "Hook")
        self.ready()
        self.assertEqual(s.bench.rows[name].goal.kind, "reach")
        self.click(p.try_)
        w.until(lambda: s.bench.checks.get(s.current.environment))
        good, luck = s.bench.checks[s.current.environment][1]
        self.assertGreater(good.success, luck.success + 0.3)
        self.click(w.shell.lesson.allow)
        w.until(lambda: s.allowed)
        for field, value in (("updates", 40), ("lanes", 16), ("evaluate_every", 10), ("evaluation_episodes", 20)):
            self.number(w.shell.lesson.boxes["budget", field], value)
        w.trigger("train")
        w.until(lambda: s.trainer is not None and s.trainer.progress.state == "finished", 200)
        w.until(lambda: s.usable())
        best = s.usable()[0].best
        policy, chance = (next(e for e in best.evaluations if (e.controller, e.split) == (c, "held-out"))
                          for c in ("policy", "random"))
        self.assertGreater(policy.success, chance.success, "it learned something that chance does not do")
        self.click(w.shell.policies.watch)
        w.until(lambda: "held-out episode" in s.recording.title)
        self.shot("workflow-trained")
        # A second job is stopped by the operator and keeps its versions.
        w.trigger("train")
        w.until(lambda: s.trainer.progress.points)
        w.trigger("train_stop")
        w.until(lambda: s.trainer.progress.state == "stopped" and not s.lab.busy(), 60)

    def use(self):
        """Game and Experiment: the policy acts in the scene, is compared, and all of it repeats."""
        w, s = self.w, self.w.studio
        self.workspace("game")
        self.pick(w.shell.match.driver, "Policy")
        w.trigger("round")
        w.until(lambda: s.round is not None and s.round.state == "finished", 60)
        w.until(lambda: s.rounds)
        self.shot("workflow-game")
        w.shell.rounds.list.setCurrentItem(w.shell.rounds.list.topLevelItem(0))
        self.click(w.shell.rounds.again)
        w.until(lambda: s.recording.title.startswith("Round with seed"))
        self.workspace("experiment")
        self.click(w.shell.trial.controllers["policy"])
        self.number(w.shell.trial.episodes, 10)
        w.trigger("trial")
        w.until(lambda: s.experiments, 60)
        self.assertTrue(s.experiments[0].verified)
        self.click(w.shell.findings.again)
        w.until(lambda: "30 of 30 episodes repeated exactly" in w.shell.findings.verdict.text())
        self.shot("workflow-experiment")

    def recover(self, root):
        """Edits survive a crash of the worker and a window that closes without saving."""
        w, s = self.w, self.w.session
        self.workspace("scene")
        self.add("sphere", "Load", (1.4, 0, 0.3))
        s.worker.process.kill()
        w.until(lambda: "stopped" in w.shell.facts.text())
        w.choose("Load")
        w.trigger("duplicate")
        w.settle()
        count = len(s.info.objects)
        self.assertEqual(self.errors(), [])
        self.reopen(root)
        w, s = self.w, self.w.session
        self.assertTrue(any("Recovered" in t for _, t in w.notes))
        self.assertEqual(len(s.info.objects), count)
        self.assertEqual(len(w.studio.policies), 2)
        w.trigger("undo")  # the steps from before the restart are still there
        w.settle()
        self.assertEqual(len(s.info.objects), count - 1)
        w.trigger("save")
        w.settle(True)
        self.assertFalse(s.dirty)
        self.assertEqual(self.errors(), [])


class Sizes(test_authoring.AuthoringCase):
    def test_every_workspace_fits(self):
        """From the smallest window to the design size, panels stay usable and nothing is cut off sideways."""
        w = self.w
        self.make()
        least = w.shell.minimumSize()
        for size in ((least.width(), least.height()), (1280, 720), (1672, 941)):
            w.shell.resize(*size)
            w.spin(0.1)
            self.assertEqual((w.shell.width(), w.shell.height()), size)
            for name in registry.OPEN:
                self.workspace(name)
                w.shell.reset_layout()
                w.spin(0.1)
                view = w.shell.stage.view if w.shell.workspace.lab else w.view
                self.assertGreaterEqual(view.width(), 300, (size, name))
                self.assertGreaterEqual(view.height(), 180, (size, name))
                self.shot(f"size-{size[0]}-{name}")
                for dock in w.shell.docks.values():
                    if not dock.isVisible() or dock.visibleRegion().isEmpty():
                        continue
                    self.assertTrue(w.shell.rect().contains(dock.geometry()), (size, name, dock.windowTitle()))
                    for area in dock.findChildren(QScrollArea):
                        if area.isVisible() and area.widget() is not None and area.widgetResizable():
                            need = area.widget().minimumSizeHint().width()
                            self.assertLessEqual(need, area.viewport().width(), (size, name, dock.windowTitle()))


if __name__ == "__main__":
    unittest.main()
