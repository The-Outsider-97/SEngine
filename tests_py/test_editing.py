"""Every edit goes through the installed worker and is checked in the published file."""

import os
import unittest
from uuid import uuid4

import numpy as np
from slai_engine.domain.contracts.asset import (
    Add, Animate, Assign, Body, Collider, Component, Duplicate, EditMaterial, Material, Merge,
    Remove, Rename, Reparent, SetComponent, Source, Transform,
)
from slai_engine.domain.contracts.rig import Clip, Joint, Keyframe, Rig, Track
from slai_engine.rigging.animation import Player, clip_of
from slai_engine.utils.engine_errors import EngineError

from slai_engine.projects.persistence import compact
import test_documents

IDENTITY = tuple(map(float, np.eye(4).flat))


def worlds(info):
    out = {}
    for obj in sorted(info.objects, key=lambda o: _depth(info, o)):
        m = np.reshape(obj.local, (4, 4))
        out[obj.id] = out[obj.parent] @ m if obj.parent else m
    return out


def _depth(info, obj):
    parents = {o.id: o.parent for o in info.objects}
    n, p = 0, obj.parent
    while p:
        n, p = n + 1, parents[p]
    return n


@unittest.skipUnless(os.getenv("SLAI_WORKER_PYTHON"), "requires installed worker")
class Editing(unittest.TestCase):
    setUp = test_documents.DocumentsTest.setUp

    def named(self, info, name):
        return next(o for o in info.objects if o.name == name)

    def parity(self, handle, info, clip, times):
        player = Player(info, clip=clip)
        for time in times:
            world, visible, _ = player.evaluate(time)
            for oid, (matrix, shown) in self.d.evaluate(handle, time).items():
                expected = np.reshape(matrix, (4, 4)).copy()
                expected[:3, 3] *= player.unit
                n = player.nodes[oid]
                np.testing.assert_allclose(world[n], expected, atol=1e-9, err_msg=f"t={time}")
                self.assertEqual(visible[n], shown, time)

    def test_rig(self):
        d = self.d
        h = d.inspect_file("rig.sgeo", adopt=True)
        info = d.inspect(h)
        self.assertEqual(info.exclusions, ())
        clip = clip_of(info.rig)
        self.assertEqual((clip.name, len(clip.tracks), len(info.rig.joints)), ("Timeline", 6, 3))
        times = [0, 0.3, 1, 1.7, 2, 3, 3.5, 4.9, 5.5, 6.9, 7, 7.5, 8]
        self.parity(h, info, clip, times)

        arm, slide = self.named(info, "arm"), self.named(info, "slide")
        wave = Clip(id=uuid4(), name="Wave", duration=2.0, tracks=(
            Track(object=arm.id, property="joint",
                  keys=(Keyframe(time=0.0, value=(-1.0,)), Keyframe(time=2.0, value=(1.0,)))),))
        rig = info.rig.model_copy(update={"clips": info.rig.clips + (wave,), "active": wave.id})
        h2 = d.edit(h, [Animate(op="animate", value=rig)], approved=True)
        changed = d.inspect(h2)
        self.assertEqual([c.name for c in changed.rig.clips], ["Timeline", "Wave"])
        self.assertEqual(changed.rig.active, wave.id)
        self.parity(h2, changed, clip_of(changed.rig), [0, 0.5, 2])
        # The dormant clip still means exactly what it did before.
        h3 = d.edit(h2, [Animate(op="animate", value=changed.rig.model_copy(update={"active": clip.id}))],
                    approved=True)
        self.parity(h3, d.inspect(h3), clip_of(d.inspect(h3).rig), times)

        outside = changed.rig.joints[0].model_copy(update={"object": uuid4()})
        with self.assertRaises(EngineError):
            d.edit(h3, [Animate(op="animate", value=Rig(joints=(outside,)))], approved=True)
        h4 = d.edit(h3, [Remove(op="remove", id=slide.id)], approved=True)
        last = d.inspect(h4)
        self.assertEqual({o.name for o in last.objects}, {"base", "arm", "pole"})
        self.assertEqual([j.object for j in last.rig.joints], [arm.id])
        self.assertEqual({t.object for c in last.rig.clips for t in c.tracks},
                         {arm.id, self.named(info, "pole").id})
        back = d.inspect(d.undo(approved=True))
        self.assertEqual((back.objects, back.rig), (d.inspect(h3).objects, d.inspect(h3).rig))

    def test_structure(self):
        d = self.d
        h = d.inspect_file("model.sgeo", adopt=True)
        before = d.inspect(h)
        panel, mount = self.named(before, "panel"), self.named(before, "mount")
        cube, paint = uuid4(), uuid4()
        component = Component(body=Body(mass=2.5, friction=0.4), collider=Collider(type="box"))
        value = Material(id=paint, name="Paint", base_color=(0.1, 0.5, 0.2, 1.0), metallic=0.0,
                         roughness=0.6, emissive=(0.0, 0.0, 0.0))
        h = d.edit(h, [
            EditMaterial(op="material", value=value),
            Add(op="add", id=cube, name="Crate", shape="box", size=(0.4, 0.5, 0.6),
                transform=IDENTITY, material=paint, component=component),
            Reparent(op="reparent", id=panel.id, value=cube),
            Rename(op="rename", id=mount.id, value="stand"),
        ], approved=True)
        self.assertEqual(h.reference.revision, before.revision + 1)
        info = d.inspect(h)
        crate = self.named(info, "Crate")
        self.assertEqual((crate.component, crate.material), (component, paint))
        self.assertIn(value, info.materials)
        np.testing.assert_allclose(np.ptp(d.latest[1].buffers[cube][0], axis=0), (0.4, 0.5, 0.6))
        self.assertEqual(self.named(info, "panel").parent, cube)
        np.testing.assert_allclose(worlds(info)[panel.id], worlds(before)[panel.id], atol=1e-9)

        oxide = next(m for m in info.materials if m.name == "oxide")
        rough = oxide.model_copy(update={"roughness": 0.9})
        h = d.edit(h, [EditMaterial(op="material", value=rough),
                       Assign(op="assign", id=cube, value=oxide.id),
                       SetComponent(op="component", id=cube, value=None),
                       Duplicate(op="duplicate", id=mount.id)], approved=True)
        info = d.inspect(h)
        self.assertIn(rough, info.materials)
        self.assertEqual(rough.textures, ("base_color",))
        self.assertIsNone(self.named(info, "Crate").component)
        self.assertEqual(self.named(info, "stand copy").local, mount.local)
        for bad in (Reparent(op="reparent", id=cube, value=panel.id),
                    Remove(op="remove", id=uuid4()),
                    Transform(op="transform", id=cube, value=(0.0,) * 16),
                    Assign(op="assign", id=cube, value=uuid4())):
            with self.subTest(bad=bad.op), self.assertRaises(EngineError):
                d.edit(h, [bad], approved=True)
        self.assertEqual(d.inspect(h), info)
        d.undo(approved=True)
        h = d.undo(approved=True)
        self.assertEqual(d.inspect(h).objects, before.objects)
        self.assertEqual(h.reference.revision, before.revision + 4)
        with self.assertRaises(EngineError):
            d.undo(approved=True)
        d.redo(approved=True)
        self.assertEqual(d.inspect(d.redo(approved=True)).objects, info.objects)

        everything = [Remove(op="remove", id=o.id) for o in info.objects if o.parent is None]
        empty = d.edit(d.latest[0], everything, approved=True)
        self.assertEqual(d.inspect(empty).objects, ())
        self.assertEqual(len(d.latest[1].instantiate()[0].snapshot().poses), 0)

    def test_merge_and_copy(self):
        d = self.d
        h = d.inspect_file("model.sgeo", adopt=True)  # millimetres
        raw = d.read(self.root / "rig.sgeo")  # centimetres
        source = d.inspect_bytes(raw)
        group = uuid4()
        shift = (1.0, 0.0, 0.0, 500.0) + IDENTITY[4:]
        merge = Merge(op="merge", id=group, name="rig", transform=shift,
                      source=Source(name="rig.sgeo", sha256=source.sha256))
        with self.assertRaises(EngineError):
            d.edit(h, [merge], approved=True)
        new = d.edit(h, [merge], merge=raw, approved=True)
        info = d.inspect(new)
        self.assertEqual(self.named(info, "rig").source, merge.source)
        self.assertEqual(len(info.objects), 8 + 1 + 5)
        self.assertFalse({o.id for o in source.objects} & {o.id for o in info.objects})
        a, b = worlds(source), worlds(info)
        for obj in source.objects:
            expected = a[obj.id].copy()
            expected[:3, 3] = expected[:3, 3] * 10 + (500, 0, 0)
            np.testing.assert_allclose(b[self.named(info, obj.name).id], expected, atol=1e-9)
        self.parity(new, info, clip_of(info.rig), [0, 1.3, 3.5, 6, 8])
        slide = next(j for j in info.rig.joints if j.kind == "prismatic")
        self.assertAlmostEqual(slide.upper, 300)

        copy = d.copy(raw, "Second", approved=True)
        info = d.inspect(copy)
        self.assertEqual((info.name, info.revision), ("Second", 1))
        self.assertNotEqual(info.document, source.document)
        self.assertEqual(info.objects, source.objects)
        preview = d.preview(raw)
        self.assertEqual(preview.info, source)
        with self.assertRaises(EngineError):
            d.copy(raw, "Third")

    def test_continuity(self):
        """Publishing keeps the worker process, and quota pressure drops only old checkpoints."""
        d = self.d
        h = first = d.inspect_file("model.sgeo", adopt=True)
        other = d.inspect_file("rig.sgeo", adopt=True)
        pid = d.worker.process.pid
        target = d.inspect(h).objects[0].id
        for i in range(3):
            h = d.edit(h, [Rename(op="rename", id=target, value=f"n{i}")], approved=True)
        self.assertEqual(d.worker.process.pid, pid)
        artifacts = self.p.manifest.artifacts
        reduced = compact(artifacts, keep=2, records=3)
        self.assertEqual(set(reduced), {h, other})
        self.assertIn(first, compact(artifacts))


class Contracts(unittest.TestCase):
    def test_rejects(self):
        oid = uuid4()
        with self.assertRaises(ValueError):
            Joint(object=oid, kind="revolute", lower=1.0, upper=0.0)
        with self.assertRaises(ValueError):
            Track(object=oid, property="joint",
                  keys=(Keyframe(time=1.0, value=(0.0,)), Keyframe(time=1.0, value=(0.0,))))
        with self.assertRaises(ValueError):
            Track(object=oid, property="translation", keys=(Keyframe(time=0.0, value=(0.0,)),))
        with self.assertRaises(ValueError):
            Rig(active=uuid4())
        with self.assertRaises(ValueError):
            Body(mass=0.0)
