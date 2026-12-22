"""Bundled assets and the pure editing helpers behind the workspaces. No toolkit needed."""

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from uuid import uuid4

import numpy as np

import test_documents
from slai_engine.assets import library
from slai_engine.domain.contracts.rig import Clip, Keyframe, Rig, Track
from slai_engine.domain.contracts.simulation import RunSettings
from slai_engine.editor.viewport.camera_controller import Camera
from slai_engine.editor.viewport.gizmos import MOVE, ROTATE, SCALE, Gizmo
from slai_engine.geometry.placement import compose, decompose, rigid_axes
from slai_engine.rigging import rig_editor
from slai_engine.rigging.animation import Player, clip_of
from slai_engine.simulation.run import Run
from slai_engine.utils.engine_errors import EngineError


class Files(unittest.TestCase):
    def test_index(self):
        listed = set(library.names())
        found = {p.relative_to(library.ROOT).as_posix() for p in library.ROOT.rglob("*.sgeo")}
        self.assertEqual(listed, found)
        for name in listed:
            self.assertGreater(len(library.read(name)), 100)
        self.assertEqual(next(iter(library.template("test-cell"))), "assets/environments/test_cell.sgeo")
        with self.assertRaises(EngineError):
            library.read("../bootstrap.py")
        with self.assertRaises(EngineError):
            library.template("other")

    def test_damage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "library"
            shutil.copytree(library.ROOT, root, ignore=shutil.ignore_patterns("__pycache__"))
            path = root / "geometry/crate.sgeo"
            data = bytearray(path.read_bytes())
            data[50] ^= 1
            path.write_bytes(data)
            with mock.patch.object(library, "ROOT", root), self.assertRaises(EngineError) as caught:
                library.read("geometry/crate.sgeo")
            self.assertEqual(caught.exception.reason, "digest_mismatch")


class Placement(unittest.TestCase):
    def test_round_trip(self):
        rng = np.random.default_rng(3)
        for _ in range(200):
            position, rotation = rng.uniform(-5, 5, 3), rng.uniform(-89, 89, 3)
            scale = rng.uniform(0.1, 4, 3)
            parts = decompose(compose(position, rotation, scale))
            for a, b in zip(parts, (position, rotation, scale)):
                np.testing.assert_allclose(a, b, atol=1e-9)
        sheared = np.eye(4)
        sheared[0, 1] = 0.5
        self.assertIsNone(decompose(sheared)[1])
        axes = rigid_axes(sheared)
        np.testing.assert_allclose(axes @ axes.T, np.eye(3), atol=1e-12)

    def test_camera(self):
        for ortho in (False, True):
            camera = Camera(target=(1, 2, 0.5), distance=4, ortho=ortho)
            points = np.array(((1, 2, 0.5), (1.4, 2.2, 0.9)))
            pixels, _ = camera.project(points, 900, 600)
            np.testing.assert_allclose(pixels[0], (450, 300), atol=1e-9)
            for p, (x, y) in zip(points, pixels):
                origin, direction = camera.ray(x, y, 900, 600)
                w = p - origin
                np.testing.assert_allclose(w - direction * (w @ direction), 0, atol=1e-9)
            framed = camera.frame((-1, -1, 0), (1, 1, 2), 1.5)
            corners = np.array(np.meshgrid((-1, 1), (-1, 1), (0, 2))).reshape(3, -1).T
            pixels, _ = framed.project(corners, 900, 600)
            self.assertTrue((pixels > 0).all() and (pixels < (900, 600)).all())

    def test_handles(self):
        camera, size = Camera(target=(0, 0, 0), distance=5), (900, 600)
        origin = np.array((0.2, 0.1, 0.0))
        axes = rigid_axes(compose((0, 0, 0), (0, 0, 30), (1, 1, 1)))
        spot = lambda p: camera.project(p, *size)[0][0]  # noqa: E731
        move = Gizmo(MOVE, origin, axes)
        start, stop = spot(origin + axes[0] * 0.3), spot(origin + axes[0] * 0.8)
        self.assertEqual(move.hit(camera, *size, *start), "x")
        np.testing.assert_allclose(move.drag("x", camera, *size, start, stop)[:3, 3], axes[0] * 0.5, atol=1e-6)
        np.testing.assert_allclose(
            move.drag("x", camera, *size, start, stop, snap=0.3)[:3, 3], axes[0] * 0.6, atol=1e-6)
        a, b = origin + axes[0] * 0.2 + axes[1] * 0.2, origin - axes[0] * 0.3 + axes[1] * 0.5
        np.testing.assert_allclose(move.drag("xy", camera, *size, spot(a), spot(b))[:3, 3], b - a, atol=1e-6)
        ring = Gizmo(ROTATE, origin, axes)
        world = ring.drag("z", camera, *size, spot(origin + axes[0]), spot(origin + axes[1]))
        np.testing.assert_allclose(world[:3, :3] @ axes[0], axes[1], atol=1e-6)
        np.testing.assert_allclose(world @ (*origin, 1), (*origin, 1), atol=1e-9)
        scale = Gizmo(SCALE, origin, axes).drag("x", camera, *size, start, stop)
        np.testing.assert_allclose(scale[:3, :3] @ axes[0], axes[0] * 8 / 3, atol=1e-5)
        np.testing.assert_allclose(scale[:3, :3] @ axes[1], axes[1], atol=1e-9)


class Rigs(unittest.TestCase):
    def setUp(self):
        self.oid = uuid4()
        rig = rig_editor.add_joint(Rig(), self.oid)
        rig = rig_editor.change_joint(rig, self.oid, lower=-2.0, upper=2.0)
        self.rig, identity = rig_editor.new_clip(rig)
        self.clip = rig_editor.add_track(clip_of(self.rig, identity), self.oid, 0.5)

    def test_keys(self):
        clip = rig_editor.put_key(self.clip, 0, 2.0, (1.5,))
        self.assertAlmostEqual(rig_editor.sample(clip.tracks[0], 1.0)[0], 1.0)
        # A key added without a value keeps the motion.
        for kind in ("linear", "cubic"):
            curve = rig_editor.set_interpolation(clip, 0, kind)
            more = rig_editor.put_key(curve, 0, 0.7)
            for t in np.linspace(0, 2, 21):
                self.assertAlmostEqual(
                    rig_editor.sample(curve.tracks[0], t)[0], rig_editor.sample(more.tracks[0], t)[0], places=6)
        self.assertEqual(rig_editor.allowed_shift(clip, {(0, 1)}, 9), 2.0)
        self.assertEqual(rig_editor.allowed_shift(clip, {(0, 0), (0, 1)}, -1), 0.0)
        moved = rig_editor.move_keys(clip, {(0, 0)}, 2.0)
        self.assertEqual([(k.time, k.value) for k in moved.tracks[0].keys], [(2.0, (0.5,))])
        self.assertEqual(rig_editor.remove_keys(clip, {(0, 0), (0, 1)}).tracks, ())
        with self.assertRaises(EngineError):
            rig_editor.put_key(clip, 0, 4.5, (0.0,))
        with self.assertRaises(EngineError):
            rig_editor.set_interpolation(clip, 0, "slerp")

    def test_span(self):
        keys = tuple(Keyframe(time=t, value=(v,)) for t, v in ((0.0, 0.0), (1.0, 1.0)))
        track = Track(object=self.oid, property="joint", keys=keys, start=1.0, speed=0.5, span=1.0)
        clip = Clip(id=uuid4(), name="Late", duration=4.0, tracks=(track,))
        self.assertEqual(rig_editor.to_clip(track, 1.0), 3.0)
        moved = rig_editor.move_keys(clip, {(0, 1)}, -1.0)
        self.assertEqual(moved.tracks[0].keys[1].time, 0.5)

    def test_joint_rules(self):
        rig = rig_editor.set_clip(self.rig, rig_editor.put_key(self.clip, 0, 2.0, (1.5,)))
        with self.assertRaises(EngineError) as caught:
            rig_editor.change_joint(rig, self.oid, upper=1.0)
        self.assertEqual(caught.exception.reason, "joint_keys")
        with self.assertRaises(EngineError):
            rig_editor.change_joint(rig, self.oid, lower=3.0)
        changed = rig_editor.change_joint(rig, self.oid, kind="prismatic")
        self.assertEqual(changed.clips[0].tracks, ())
        self.assertEqual(rig_editor.remove_joint(rig, self.oid).joints, ())
        self.assertIsNone(rig_editor.remove_clip(rig, rig.clips[0].id).active)


@unittest.skipUnless(os.getenv("SLAI_WORKER_PYTHON"), "requires installed worker")
class Assets(unittest.TestCase):
    setUp = test_documents.DocumentsTest.setUp

    def test_compile_and_play(self):
        for name in library.names():
            path = self.root / Path(name).name
            path.write_bytes(library.read(name))
            handle = self.d.inspect_file(path.name, adopt=True)
            asset, _ = self.d.compile(handle)
            self.assertEqual(asset.info.exclusions, (), name)
            if name == "environments/test_cell.sgeo":
                cell = asset
            if name == "rigs/robot_arm.sgeo":
                rig = asset.info.rig
                self.assertEqual([c.name for c in rig.clips], ["Arm reach", "Grip"])
                player = Player(asset.info, clip=clip_of(rig))
                for time in (0.0, 0.7, 2.0, 3.1, 4.0):
                    world, _, _ = player.evaluate(time)
                    for oid, (matrix, _) in self.d.evaluate(handle, time).items():
                        np.testing.assert_allclose(
                            world[player.nodes[oid]], np.reshape(matrix, (4, 4)), atol=1e-9)
        digests = []
        for seed in (42, 42, 7):
            run = Run(cell, RunSettings(seed=seed))
            run.advance(run.total)
            digests.append(run.digest())
        self.assertEqual(digests[0], digests[1])
        self.assertNotEqual(digests[0], digests[2])


if __name__ == "__main__":
    unittest.main()
