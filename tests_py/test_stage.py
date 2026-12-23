"""What the task view draws and where its camera looks. No window needed."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from uuid import uuid4

import numpy as np

import test_movement
from slai_engine.domain.contracts.authored import Compiled, Mount, Part, SceneModel
from slai_engine.simulation import recording
from slai_engine.simulation.authored import register

BODY, ROCK = test_movement.IDS["body"], uuid4()
TOOLKIT = find_spec("PySide6") is not None and find_spec("moderngl") is not None


@unittest.skipUnless(TOOLKIT, "needs PySide6 and moderngl")
class View(unittest.TestCase):
    def setUp(self):
        from slai_engine.editor.viewport import stage_view

        self.stage = stage_view
        # A rock after the creature: the native engine puts it before the limbs, so rows and parts differ.
        old = test_movement.SCENE
        rock = Part(name="rock", object=ROCK, kind="static", position=(3, 3, 0.2), rotation=(0, 0, 0), shape="box",
                    half=(0.2, 0.2, 0.2))
        scene = SceneModel(document=old.document, revision=1, sha256="0" * 64, parts=(*old.parts, rock), mounts=(
            *old.mounts, Mount(object=ROCK, name="rock", part=None, position=(3, 3, 0.2), rotation=(0, 0, 0))))
        definition = test_movement.task()[1].plan.definition
        self.compiled = Compiled(definition=definition, scene=scene, moves=tuple(test_movement.steps(120) for _ in definition.moves))
        kind = register(self.compiled)
        self.task = kind(self.compiled.parameters())
        self.task.reset(3)
        solids = recording.solids(self.task)
        self.rows = [[s.name for s in solids].index(p.name) for p in scene.parts]
        self.assertNotEqual(self.rows, sorted(self.rows))

    def test_every_object_hangs_on_its_own_part(self):
        surfaces = [SimpleNamespace(id=m.object) for m in self.compiled.scene.mounts]
        mounts = self.stage.Mounts(self.compiled, surfaces, self.rows)
        for _ in range(8):
            self.task.step(1)
        placed = mounts.place(recording.poses(self.task))
        for m, pose in zip(self.compiled.scene.mounts, placed):
            wanted = m.position if m.part is None else [r[3] for r in self.task.frame(m.part)[:3]]
            np.testing.assert_allclose(pose[:3, 3], wanted, atol=1e-9)

    def test_the_camera_travels_with_a_creature(self):
        box = self.stage.travelling(self.compiled, None, None, self.rows)
        view = SimpleNamespace(track=box, goal=None, fit=None, camera=self.stage.Camera(), width=lambda: 900, height=lambda: 600,
                               asset=SimpleNamespace(index=SimpleNamespace(surfaces=self.rows)))

        def look():
            view.matrices = recording.poses(self.task)
            self.stage.StageView.go_along(view)
            return np.array(view.camera.target), np.array([r[3] for r in self.task.frame(1)[:3]])

        first, body = look()
        self.assertLess(np.linalg.norm(first - body), 0.3)
        self.assertLess(view.camera.distance, 5)  # the rock and the floor do not count
        view.camera = view.camera.orbit(0.4, 0.1).pan(0.1, 0.0).zoom(1.5)
        own, turned, far = np.array(view.camera.target), view.camera.yaw, view.camera.distance
        for _ in range(30):
            self.task.step(1)
        then, later = look()
        self.assertGreater(np.linalg.norm(later - body), 0.2)
        np.testing.assert_allclose(then - own, later - body, atol=0.06)  # what the user changed stays
        self.assertEqual(view.camera.yaw, turned)
        self.assertAlmostEqual(view.camera.distance / far, 1, delta=0.2)
        view.goal = np.array(later) + (0, -2, 0)  # a target that is far away stays in view
        look()
        self.assertGreater(view.camera.distance, 1.5 * far)

    def test_a_scene_without_a_creature_keeps_its_view(self):
        parts = [p for p in self.compiled.scene.parts if p.kind == "static"]
        still = SimpleNamespace(scene=SimpleNamespace(parts=parts))
        self.assertIsNone(self.stage.travelling(still, None, None, [0, 1]))


if __name__ == "__main__":
    unittest.main()
