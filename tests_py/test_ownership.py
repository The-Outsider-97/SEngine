"""E02: a document whose editable model belongs to SPADRA Modeller. Real files of the real program, read back by it."""

import json
import os
import shutil
import subprocess
import unittest
from pathlib import Path
from unittest import mock
from uuid import uuid4

import numpy as np
from slai_engine.api.contracts.requests import Distance
from slai_engine.domain.contracts.asset import (
    Add, Animate, Assign, Body, Component, Detach, Duplicate, Merge, Remove, Rename, Reparent, SetComponent, Source,
    Transform,
)
from slai_engine.domain.contracts.rig import Joint, Rig
from slai_engine.projects.persistence import head
from slai_engine.utils.engine_errors import EngineError
from slai_engine.utils.engine_helpers import digest

import test_documents
import test_editor

if test_editor.TOOLKIT:
    from PySide6.QtWidgets import QMessageBox

    from slai_engine.editor.shell.session import held

READY = all(os.getenv(n) for n in ("SLAI_WORKER_PYTHON", "SPADRA_ROOT", "SPADRA_PYTHON"))
METRE = 1e-6  # how far a point may move through a rigid transform and a change of unit
HOLDS = {"bodies", "dimensions", "links", "materials", "modifiers", "params", "visibility", "voids"}
IDENTITY = tuple(map(float, np.eye(4).flat))


def modeller(*args):
    out = subprocess.run([os.environ["SPADRA_PYTHON"], "-B", str(Path(__file__).with_name("generate_modeller.py")), *map(str, args)],
                         env=dict(os.environ, PYTHONPATH=os.environ["SLAI_ROOT"]), capture_output=True, text=True, timeout=60)
    if out.returncode:
        raise AssertionError(out.stderr[-2000:])
    return out.stdout


def nearest(points, others):
    """The largest distance from a point of one set to the closest of the other."""
    a, b = np.asarray(points, float), np.asarray(others, float)
    return max(np.sqrt(((a[:, None] - b[None]) ** 2).sum(2)).min(1).max(), np.sqrt(((b[:, None] - a[None]) ** 2).sum(2)).min(1).max())


@unittest.skipUnless(READY, "requires the installed worker and SPADRA with its own Python")
class Ownership(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import tempfile

        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.files = Path(folder.name).resolve()
        modeller("make", cls.files)

    def setUp(self):
        test_documents.DocumentsTest.setUp(self)
        for path in self.files.glob("*.sgeo"):
            shutil.copy(path, self.root / path.name)
        self.source = (self.root / "stand.sgeo").read_bytes()

    def refused(self, code, reason, work, *args, **values):
        with self.assertRaises(EngineError) as caught:
            work(*args, **values)
        self.assertEqual((caught.exception.code, caught.exception.reason), (code, reason))

    def named(self, info, name):
        return next(o for o in info.objects if o.name == name)

    def points(self, handle):
        """World positions in metres of every object, as the engine places them."""
        asset, _ = self.d.compile(handle)
        frames = {s.id: np.reshape(s.frame, (4, 4)) for s in asset.index.surfaces}
        return {oid: np.asarray(m.positions) @ frames[oid][:3, :3].T + frames[oid][:3, 3]
                for oid, m in asset.meshes.items() if len(m.positions)}

    def test_inspect_compile_and_save_keep_everything(self):
        h = self.d.inspect_file("stand.sgeo", adopt=True)
        info = self.d.inspect(h)
        owner = info.authoring
        self.assertEqual((owner.app, owner.state, owner.unit, owner.changed), ("SPADRA Modeller", "intact", "mm", False))
        self.assertEqual(set(owner.holds), HOLDS)
        self.assertEqual(info.exclusions, ())
        reference = {k: np.array(v) for k, v in json.loads((self.files / "shapes.json").read_text()).items()}
        shown = self.points(h)
        self.assertEqual({str(k) for k in shown}, set(reference))
        for oid, points in shown.items():
            self.assertLess(nearest(points, reference[str(oid)]), METRE)
        self.assertEqual(self.p.resolve(h), self.source)
        self.d.save(h, "again.sgeo", approved=True)
        self.assertEqual((self.root / "again.sgeo").read_bytes(), self.source)
        first, again = json.loads(modeller("open", self.files / "stand.sgeo", self.root / "again.sgeo"))
        self.assertEqual(first, again)
        self.assertEqual((again["kind"], again["warnings"], again["revision"]), ("modeller", [], owner.revision))
        self.assertEqual(again["objects"]["Plate"][1], "Plate outline")  # the drawing it came from

    def test_every_edit_is_refused(self):
        d = self.d
        h = d.inspect_file("stand.sgeo", adopt=True)
        info = d.inspect(h)
        post, base, frame = (self.named(info, n) for n in ("Post", "Base", "Frame"))
        other = (self.root / "model.sgeo").read_bytes()
        merge = Merge(op="merge", id=uuid4(), name="Part", transform=IDENTITY, source=Source(name="model.sgeo", sha256=digest(other)))
        changes = (
            Rename(op="rename", id=post.id, value="Pole"), Transform(op="transform", id=post.id, value=IDENTITY),
            SetComponent(op="component", id=post.id, value=Component(body=Body())), Reparent(op="reparent", id=post.id, value=base.id),
            Remove(op="remove", id=post.id), Duplicate(op="duplicate", id=post.id), Assign(op="assign", id=post.id, value=None),
            Add(op="add", id=uuid4(), name="Box", shape="box", transform=IDENTITY),
            Animate(op="animate", value=Rig(joints=(Joint(object=frame.id, kind="revolute", axis=(0.0, 0.0, 1.0), lower=-1.0, upper=1.0),))),
        )
        for change in changes:
            with self.subTest(change.op):
                self.refused("permission", "authored_source", d.edit, h, [change], approved=True)
        self.refused("permission", "authored_source", d.edit, h, [merge], approved=True, merge=other)
        self.refused("permission", "authored_source", d.edit, h, [changes[0], Detach(op="detach")], approved=True)
        self.assertEqual(head(self.p.validate(), info.document), h)
        self.assertEqual(self.p.resolve(h), self.source)
        self.assertEqual(d.worker.call(Distance(op="spatial.distance", source=(0.0, 0.0, 0.0), target=(3.0, 4.0, 0.0))).distance, 5.0)

    def test_an_independent_version(self):
        d = self.d
        h = d.inspect_file("stand.sgeo", adopt=True)
        info = d.inspect(h)
        before = self.points(h)
        frame, base, post, plate = (self.named(info, n) for n in ("Frame", "Base", "Post", "Plate"))
        moved = np.reshape(frame.local, (4, 4)).copy()
        moved[:3, 3] += (250.0, 0.0, 500.0)
        new = d.edit(h, [Detach(op="detach"), Transform(op="transform", id=frame.id, value=tuple(map(float, moved.flat))),
                         Reparent(op="reparent", id=post.id, value=base.id), Duplicate(op="duplicate", id=base.id),
                         Remove(op="remove", id=plate.id)], approved=True)
        after = d.inspect(new)
        self.assertEqual((after.document, after.revision, after.authoring), (info.document, info.revision + 1, None))
        kept = after.origin
        self.assertEqual((kept.document, kept.revision, kept.sha256, kept.source), (info.document, info.revision, digest(self.source), info.authoring))
        shown = self.points(new)
        mesh = {o.parent: o.id for o in info.objects if o.id in before}
        for part in (base, post):  # reparenting keeps the place, so only the frame's move is left
            self.assertLess(nearest(shown[mesh[part.id]], before[mesh[part.id]] + (0.25, 0, 0.5)), METRE)
        self.assertNotIn(mesh[plate.id], shown)
        # Nothing replaces the only file that holds the editable model.
        self.refused("conflict", "authored_file", d.save, new, "stand.sgeo", expected=digest(self.source), approved=True)
        self.assertEqual((self.root / "stand.sgeo").read_bytes(), self.source)
        d.save(new, "stand_edited.sgeo", approved=True)
        d.save(new, "stand_edited.sgeo", expected=after.sha256, approved=True)
        out, = json.loads(modeller("open", self.root / "stand_edited.sgeo"))
        self.assertEqual((out["kind"], out["skipped"], out["unit"]), ("imported", [], "mm"))
        self.assertLess(nearest(out["points"], np.concatenate(list(shown.values()))), METRE)
        # A second one is not possible, and an ordinary edit is.
        self.refused("conflict", None, d.edit, new, [Detach(op="detach")], approved=True)
        third = d.edit(new, [Rename(op="rename", id=post.id, value="Pole")], approved=True)
        self.assertEqual(d.inspect(third).origin, kept)
        # Undo returns to the model itself, whole.
        d.undo(approved=True)
        back = d.undo(approved=True)
        self.assertEqual(d.inspect(back).authoring, info.authoring)
        self.assertIsNone(d.inspect(back).origin)
        d.save(back, "stand.sgeo", expected=digest(self.source), approved=True)
        first, again = json.loads(modeller("open", self.files / "stand.sgeo", self.root / "stand.sgeo"))
        self.assertEqual(first, again)
        self.assertEqual(d.inspect(d.redo(approved=True)).origin, kept)

    def test_copies_and_imports_say_where_they_come_from(self):
        d = self.d
        stand = d.inspect_file("stand.sgeo", adopt=True)
        info, shapes = d.inspect(stand), np.concatenate(list(self.points(stand).values()))
        copy = d.copy(self.source, "Copy", approved=True)
        copied = d.inspect(copy)
        self.assertNotEqual(copied.document, info.document)
        self.assertEqual((copied.revision, copied.authoring), (1, None))
        self.assertEqual((copied.origin.document, copied.origin.sha256, copied.origin.source), (info.document, digest(self.source), info.authoring))
        self.assertLess(nearest(np.concatenate(list(self.points(copy).values())), shapes), METRE)
        again = d.inspect(d.copy(self.p.resolve(copy), "Copy 2", approved=True))
        self.assertEqual(again.origin, copied.origin)  # still the first source
        # The same file name twice, with other content the second time, into a document in metres.
        modeller("revise", self.root / "stand.sgeo")
        revised = (self.root / "stand.sgeo").read_bytes()
        self.assertNotEqual(revised, self.source)
        cell = d.copy(library(), "Cell", approved=True)
        self.assertEqual(d.inspect(cell).unit, "m")
        known = {o.id for o in d.inspect(cell).objects}
        keys = uuid4(), uuid4()
        for key, data in zip(keys, (self.source, revised)):
            cell = d.edit(cell, [Merge(op="merge", id=key, name="Stand", transform=IDENTITY, source=Source(name="stand.sgeo", sha256=digest(data)))],
                          approved=True, merge=data)
        placed = d.inspect(cell)
        self.assertIsNone(placed.authoring)
        roots = {o.id: o.source for o in placed.objects if o.source and o.id in keys}
        self.assertEqual([roots[k].origin.sha256 for k in keys], [digest(self.source), digest(revised)])
        self.assertEqual([roots[k].origin.document for k in keys], [info.document] * 2)
        self.assertLess(roots[keys[0]].origin.source.revision, roots[keys[1]].origin.source.revision)
        above = {o.id: o.parent for o in placed.objects}

        def root(oid):
            while above[oid] is not None and oid not in keys:
                oid = above[oid]
            return oid

        shown = self.points(cell)
        self.assertLess(nearest(np.concatenate([p for o, p in shown.items() if root(o) == keys[0]]), shapes), METRE)
        self.assertTrue(known < set(above))
        # The file moved on, so the older checkpoint is not written over it.
        self.refused("conflict", None, d.save, stand, "stand.sgeo", expected=digest(self.source), approved=True)
        self.assertEqual((self.root / "stand.sgeo").read_bytes(), revised)

    def test_damaged_and_newer_models_stay_protected(self):
        states = {"digest": "damaged", "cut": "damaged", "text": "damaged", "encoding": "damaged", "shape": "damaged",
                  "bomb": "damaged", "nested": "damaged", "newer": "unknown"}
        for name, state in states.items():
            with self.subTest(name):
                data = (self.root / f"{name}.sgeo").read_bytes()
                info = self.d.inspect_file(f"{name}.sgeo")
                self.assertEqual(info.authoring.state, state)
                self.assertEqual("model" in info.authoring.holds, state == "damaged")
                self.assertEqual((self.root / f"{name}.sgeo").read_bytes(), data)
        h = self.d.inspect_file("digest.sgeo", adopt=True)
        info = self.d.inspect(h)
        rename = Rename(op="rename", id=info.objects[0].id, value="Other")
        self.refused("permission", "authored_source", self.d.edit, h, [rename], approved=True)
        # Even here the operator can go on, and the record says that the source was damaged.
        new = self.d.inspect(self.d.edit(h, [Detach(op="detach"), rename], approved=True))
        self.assertEqual((new.origin.source.state, new.origin.source.model), ("damaged", None))

    def test_a_failed_batch_leaves_the_source(self):
        h = self.d.inspect_file("stand.sgeo", adopt=True)
        for bad in (Rename(op="rename", id=uuid4(), value="Nobody"), Reparent(op="reparent", id=uuid4(), value=None)):
            with self.assertRaises(EngineError):
                self.d.edit(h, [Detach(op="detach"), bad], approved=True)
        self.assertEqual(head(self.p.validate(), h.reference.artifact_id), h)
        self.assertEqual(self.p.resolve(h), self.source)
        self.assertEqual(self.d.history_of(h.reference.artifact_id).undo, [])

    def test_a_document_edited_before_this_protection(self):
        """Such files exist: the Modeller would open them and not show the edit."""
        h = self.d.inspect_file("before.sgeo", adopt=True)
        info = self.d.inspect(h)
        self.assertTrue(info.authoring.changed)
        self.assertEqual(self.named(info, "Post").component.body.mass, 2.0)
        new = self.d.inspect(self.d.edit(h, [Detach(op="detach"), Rename(op="rename", id=self.named(info, "Post").id, value="Pole")], approved=True))
        self.assertEqual(self.named(new, "Pole").component.body.mass, 2.0)  # the earlier edit is kept
        self.assertTrue(new.origin.source.changed)


def library():
    from slai_engine.assets import library as shipped

    return shipped.read("environments/test_cell.sgeo")


@unittest.skipUnless(READY and test_editor.TOOLKIT, "requires the installed worker, SPADRA and the editor extra")
class InTheEditor(test_editor.EditorCase):
    """What the operator sees and decides. Drives the real window."""

    @classmethod
    def setUpClass(cls):
        Ownership.setUpClass.__func__(cls)
        cls.made, cls.files = cls.files, test_editor.EditorCase.files

    def open(self, name="stand.sgeo"):
        w = self.w
        shutil.copy(self.made / name, w.session.project.root / name)
        w.session.open_document(name)
        w.until(lambda: w.session.path == name)
        w.settle()
        return w.session

    def answer(self, yes):
        """Press a button of the question, and keep what it said."""
        said = []

        def pressed(box):
            said.append(box.text() + " " + box.informativeText())
            return next(b for b in box.buttons() if (b.text() == "Make independent version") == yes)

        return said, mock.patch.multiple(QMessageBox, exec=lambda box: 0, clickedButton=pressed)

    def test_the_first_edit_asks_and_undo_returns(self):
        w, s = self.w, self.open()
        self.assertTrue(any(level == "info" and "SPADRA Modeller owns this model" in t for level, t in w.notes), w.notes)
        before, post = s.info, w.named("Post")
        source = (s.project.root / "stand.sgeo").read_bytes()
        said, asked = self.answer(False)
        with asked:
            self.assertFalse(s.edit("Rename", [Rename(op="rename", id=post.id, value="Pole")]))
        self.assertEqual((s.info, len(said)), (before, 1))
        for word in (held(before.authoring), "Undo returns to it"):
            self.assertIn(word, said[0])
        said, asked = self.answer(True)
        with asked:
            self.assertTrue(s.edit("Rename", [Rename(op="rename", id=post.id, value="Pole")]))
            w.settle()
            self.assertTrue(s.edit("Rename", [Rename(op="rename", id=post.id, value="Mast")]))
            w.settle()
        self.assertEqual(len(said), 1, "one question for each document")
        self.assertIsNone(s.info.authoring)
        self.assertEqual((s.info.document, s.info.origin.revision, s.info.origin.source.unit),
                         (before.document, before.revision, "mm"))
        s.select([post.id])
        w.spin()
        self.assertIn("Independent copy of a SPADRA Modeller document", w.shell.properties.source.name.toolTip())
        for _ in range(2):
            w.trigger("undo")
            w.settle()
        self.assertEqual((s.info.objects, s.info.authoring, s.info.origin), (before.objects, before.authoring, None))
        self.assertEqual((s.project.root / "stand.sgeo").read_bytes(), source)
        s.save("undone.sgeo")
        w.settle()
        first, again = json.loads(modeller("open", self.made / "stand.sgeo", s.project.root / "undone.sgeo"))
        self.assertEqual(first, again)  # the Modeller still has everything it can edit
        self.assertEqual(self.errors(), [])

    def test_saving_never_replaces_the_editable_model(self):
        w, s = self.w, self.open()
        source = (s.project.root / "stand.sgeo").read_bytes()
        with self.answer(True)[1]:
            s.edit("Rename", [Rename(op="rename", id=w.named("Post").id, value="Pole")])
            w.settle()
        chosen = []
        with mock.patch.object(w.shell, "save_as", lambda: chosen.append(True)):
            s.save()
            w.until(lambda: chosen)
        self.assertEqual((s.project.root / "stand.sgeo").read_bytes(), source)
        s.save("stand here.sgeo")
        w.settle()
        self.assertEqual((s.path, s.dirty), ("stand here.sgeo", False))
        self.assertEqual(*json.loads(modeller("open", self.made / "stand.sgeo", s.project.root / "stand.sgeo")))

    def test_a_damaged_model_is_shown_and_said(self):
        self.open("digest.sgeo")
        self.assertTrue(any(level == "warning" and "damaged" in t for level, t in self.w.notes), self.w.notes)
