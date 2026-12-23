"""Integration with an actual pinned writer, service process and native runtime."""

import json
import os
import shutil
import subprocess
import tempfile
import time
import unittest
from concurrent.futures import CancelledError
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import numpy as np
from slai_engine.api.endpoints.documents import Documents
from slai_engine.domain.contracts.asset import (
    Add, Body, Collider, Component, EditMaterial, Rename, SetComponent, Transform,
)
from slai_engine.utils.engine_errors import EngineError

from slai_engine.assets.compiler import decode
from slai_engine.commands.dispatcher import commit
from slai_engine.integrations.slai.client import Worker
from slai_engine.projects import persistence
from slai_engine.projects.project_manager import Project
from slai_engine.settings import load_settings


@unittest.skipUnless(os.getenv("SLAI_WORKER_PYTHON"), "requires installed worker")
class DocumentsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name).resolve()
        key = base / "key"
        key.write_text(os.urandom(32).hex())
        key.chmod(0o600)
        self.p = Project.create(base / "demo")
        self.root = self.p.root
        self.python = os.environ["SLAI_WORKER_PYTHON"]
        self.upstream = os.environ["SLAI_ROOT"]
        self.args = (
            load_settings(project=self.root),
            Path(self.upstream),
            Path(self.python),
            base / "state",
            key,
        )
        self.d = Documents(Worker(self.p, *self.args, edit_documents=True))
        self.addCleanup(self.d.close)
        subprocess.run(
            [
                self.python,
                "-B",
                str(Path(__file__).with_name("generate_sgeo.py")),
                str(self.root),
            ],
            check=True,
            env=dict(os.environ, PYTHONPATH=self.upstream),
            timeout=30,
        )

    def test_buffers_cache_and_native(self):
        d = self.d
        h = d.inspect_file("model.sgeo", adopt=True)
        a, r = d.submit(h).result(timeout=60)
        self.assertFalse(r.hit)
        world, handles = a.instantiate(((0, 0, 0), (10, 0, 0)))
        self.assertEqual(len(handles), 16)
        poses = world.snapshot().poses
        reference = json.loads((self.root / "reference.json").read_text())
        for oid, mesh in a.meshes.items():
            ref = reference[str(oid)]
            matrix = np.array(ref["world"]).reshape(4, 4)
            expected = np.array(ref["mesh"]["vertices"]) @ matrix[:3, :3].T / 1000
            faces = np.array(ref["mesh"]["faces"])
            if np.linalg.det(matrix[:3, :3]) < 0:
                faces = faces[:, [0, 2, 1]]
            np.testing.assert_allclose(mesh.positions, expected, rtol=1e-12, atol=1e-12)
            np.testing.assert_array_equal(mesh.triangles, faces)
            np.testing.assert_allclose(mesh.uv, ref["mesh"].get("uvs", []))
            np.testing.assert_allclose(np.linalg.norm(mesh.normals, axis=1), 1)
            self.assertEqual(json.loads(mesh.material_json), ref["material"] or {})
            copies = [p for p in poses if p.component.object == str(oid)]
            self.assertEqual(len(copies), 2)
            self.assertIs(copies[0].component.mesh, copies[1].component.mesh)
            np.testing.assert_allclose(
                copies[0].world[3:12:4], matrix[:3, 3] / 1000, atol=1e-12
            )
            self.assertAlmostEqual(copies[1].world[3] - copies[0].world[3], 10)
        self.assertEqual(len(a.textures), 1)
        self.assertAlmostEqual(
            world.ray((1.25, 0, 3), (0, 0, -1)).distance, 0.925, places=9
        )
        world.start()
        world.step(world.snapshot().stamp, 4)
        for _ in range(10):
            clone = world.clone()
            del clone
        self.assertTrue(d.compile(h)[1].hit)
        self.assertFalse(d.compile(h, 16)[1].hit)
        entry = d.worker.directory / ("meshes-" + str(h.project)) / a.index.key
        data = entry.read_bytes()
        for bad in (data[:-1], data + b"x", b"bad!" + data[4:]):
            with self.assertRaises(ValueError):
                decode(bad, a.info, a.index.key)
        with self.assertRaises(ValueError):
            decode(data, a.info, "0" * 64)
        entry.write_bytes(b"corrupt")
        self.assertFalse(d.compile(h)[1].hit)
        self.assertEqual(entry.read_bytes(), data)
        with self.assertRaises(EngineError):
            d.inspect(h.model_copy(update={"project": uuid4()}))

    def test_transaction(self):
        d = self.d
        h = d.inspect_file("model.sgeo", adopt=True)
        before = d.inspect(h)
        panel = next(o for o in before.objects if o.name == "panel")
        local = list(panel.local)
        local[3] = 750.0
        changes = (
            Rename(op="rename", id=panel.id, value="door"),
            Transform(op="transform", id=panel.id, value=tuple(local)),
        )
        with self.assertRaises(EngineError):
            d.edit(h, changes)
        with self.assertRaises(EngineError):
            d.edit(
                h,
                changes + (Rename(op="rename", id=uuid4(), value="invalid"),),
                approved=True,
            )
        self.assertEqual(d.inspect(h), before)
        real = persistence.atomic_write

        def interrupted(path, data):
            if path.name == "project.json":
                raise OSError("interrupted before manifest replace")
            real(path, data)

        with (
            patch.object(persistence, "atomic_write", interrupted),
            self.assertRaises(OSError),
        ):
            d.edit(h, changes, approved=True)
        self.assertEqual(Project(self.root).resolve(h), self.p.resolve(h))
        with persistence.locked(self.p), self.assertRaises(EngineError):
            d.edit(h, changes, approved=True)
        new = d.edit(h, changes, approved=True)
        self.assertEqual(new.reference.revision, before.revision + 1)
        with self.assertRaises(EngineError):
            d.edit(h, changes, approved=True)
        with self.assertRaises(EngineError):
            d.compile(h)
        with self.assertRaises(EngineError):
            d.save(new, "model.sgeo", approved=True)
        d.save(new, "model.sgeo", expected=before.sha256, approved=True)
        reopened = d.inspect_file("model.sgeo")
        self.assertEqual(reopened, d.inspect(new))
        self.assertEqual(reopened.objects[1].name, "door")
        self.assertEqual(reopened.objects[1].local, tuple(local))
        self.assertEqual(
            Project(self.root).resolve(new), (self.root / "model.sgeo").read_bytes()
        )
        undo = d.undo(approved=True)
        self.assertEqual(d.inspect(undo).objects, before.objects)
        redo = d.redo(approved=True)
        self.assertEqual(d.inspect(redo).objects, reopened.objects)
        reader = Documents(Worker(Project(self.root), *self.args))
        self.addCleanup(reader.close)
        self.assertEqual(reader.inspect(redo).objects, reopened.objects)
        with self.assertRaises(EngineError):
            reader.edit(redo, changes, approved=True)

    def test_incremental(self):
        """Reusing unchanged surfaces gives exactly the bytes of a compile from nothing."""
        d = self.d
        h = d.inspect_file("model.sgeo", adopt=True)
        info = d.inspect(h)
        panel = next(o for o in info.objects if o.name == "panel")
        moved, scaled = list(panel.local), list(panel.local)
        moved[3] += 100.0
        scaled[0] *= 1.5
        for change in (
            Transform(op="transform", id=panel.id, value=tuple(moved)),  # only the frame differs
            Transform(op="transform", id=panel.id, value=tuple(scaled)),  # baked into the vertices
            EditMaterial(op="material", value=info.materials[0].model_copy(update={"roughness": 0.25})),
        ):
            h = d.edit(h, (change,), approved=True)
            edited = d.latest[1]
            other = Documents(Worker(self.p, *self.args[:3], self.root.parent / f"fresh-{uuid4().hex}", self.args[4]))
            try:
                full, result = other.compile(h)
            finally:
                other.close()
            self.assertFalse(result.hit)
            self.assertEqual(edited.index, full.index)
            # An edit runs the basic checks, a first compile adds the strict advice.
            self.assertEqual(edited.info.model_copy(update={"diagnostics": full.info.diagnostics}), full.info)
            for oid, buffers in full.buffers.items():
                for a, b in zip(edited.buffers[oid], buffers):
                    self.assertEqual(np.asarray(a).tobytes(), np.asarray(b).tobytes())

    def test_more_than_a_hundred_objects(self):
        """SLAI answers a query with a hundred objects unless it is asked for more. None may be lost."""
        d = self.d
        h = d.inspect_file("model.sgeo", adopt=True)
        before = {o.id for o in d.inspect(h).objects}
        eye = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
        solid = Component(collider=Collider(type="box", size=(0.1, 0.1, 0.1), center=(0.0, 0.0, 0.0)))
        added = [uuid4() for _ in range(130)]
        h = d.edit(h, [Add(op="add", id=i, name=f"part {n}", shape="group", transform=eye) for n, i in enumerate(added)],
                   approved=True)
        self.assertEqual({o.id for o in d.inspect(h).objects}, before | set(added))
        self.assertEqual(set(d.evaluate(h, 0.0)), before | set(added))
        # Several changes of the same object and of others go in one step, in their order.
        body = Component(body=Body(mass=2.0), collider=solid.collider)
        h = d.edit(h, [SetComponent(op="component", id=added[0], value=solid), Rename(op="rename", id=added[0], value="first"),
                       SetComponent(op="component", id=added[0], value=body), SetComponent(op="component", id=added[1], value=solid),
                       SetComponent(op="component", id=added[1], value=None)], approved=True)
        found = {o.id: o for o in d.inspect(h).objects}
        self.assertEqual((found[added[0]].component, found[added[0]].name, found[added[1]].component), (body, "first", None))

    def test_undo_survives_a_restart(self):
        d = self.d
        h = first = d.inspect_file("model.sgeo", adopt=True)
        panel = next(o for o in d.inspect(h).objects if o.name == "panel")
        for name in ("one", "two", "three"):
            h = d.edit(h, (Rename(op="rename", id=panel.id, value=name),), approved=True)
        d.undo(approved=True)
        document = h.reference.artifact_id
        d.close()

        def again():
            session = Documents(Worker(self.p, *self.args, edit_documents=True))
            self.addCleanup(session.close)
            session.show(document)
            return session

        def name(session, handle):
            return next(o for o in session.inspect(handle).objects if o.id == panel.id).name

        d = again()
        self.assertEqual((len(d.history.undo), len(d.history.redo)), (2, 1))
        self.assertEqual(name(d, d.redo(approved=True)), "three")
        for expected in ("two", "one", "panel"):
            now = d.undo(approved=True)
            self.assertEqual(name(d, now), expected)
        self.assertFalse(d.history.undo)
        d.close()
        # A checkpoint that this journal does not know ends it, rather than undoing the wrong thing.
        other = Documents(Worker(self.p, *self.args, edit_documents=True))
        other._start()
        commit(other.worker, now, (Rename(op="rename", id=panel.id, value="x"),), True)
        other.close()
        d = again()
        self.assertEqual((d.history.undo, d.history.redo), ([], []))
        self.assertNotEqual(first, now)

    def test_hostile_and_versions(self):
        d = self.d
        (self.root / "short.sgeo").write_bytes(
            (self.root / "model.sgeo").read_bytes()[:-32]
        )
        try:
            (self.root / "link.sgeo").symlink_to(self.root / "model.sgeo")
        except OSError:  # Windows accounts need a privilege for symlinks, not hard links.
            os.link(self.root / "model.sgeo", self.root / "link.sgeo")
        with (self.root / "big.sgeo").open("wb") as stream:
            stream.truncate((16 << 20) + 1)
        for name in (
            "unsafe",
            "short",
            "unknown",
            "duplicate",
            "missing",
            "singular",
            "degenerate",
            "link",
            "big",
            "../key",
        ):
            with self.subTest(name=name), self.assertRaises(EngineError):
                d.inspect_file(name + ".sgeo", adopt=True)
        self.assertEqual(self.p.validate().revision, 1)
        for version in ("0.1.0", "0.2.0"):
            self.assertEqual(d.inspect_file(version + ".sgeo").version, version)
        old = d.inspect_file("0.1.0.sgeo", adopt=True)
        a, _ = d.compile(old)
        new = d.edit(
            old,
            [Rename(op="rename", id=a.info.objects[0].id, value="updated")],
            approved=True,
        )
        self.assertEqual(d.inspect(new).version, "0.3.0")
        self.assertEqual(d.inspect_file("0.1.0.sgeo").version, "0.1.0")
        h = d.inspect_file("animated.sgeo", adopt=True)
        self.assertIn("tracks", d.inspect(h).animation)
        with self.assertRaises(EngineError) as err:
            d.compile(h)
        self.assertEqual(err.exception.code, "capability")

    def test_cancel_stale(self):
        d = self.d
        h = d.inspect_file("model.sgeo", adopt=True)
        d.inspect(h)
        future = d.submit(h, 128)
        with self.assertRaises(EngineError):
            d.submit(h)
        d.cancel()
        with self.assertRaises((EngineError, CancelledError)):
            future.result(timeout=40)
        d.inspect(h)
        future = d.submit(h, 128)
        original = self.p.manifest
        real = self.root / "project.json"
        persistence.atomic_write(
            real,
            original.model_copy(update={"revision": original.revision + 1})
            .model_dump_json()
            .encode(),
        )
        with self.assertRaises(EngineError):
            future.result(timeout=40)

    @unittest.skipUnless(os.getenv("SPADRA_ROOT"), "requires SPADRA assets")
    def test_spadra(self):
        import psutil

        for relative in (
            "tests/fixtures/panels/panel_wide_cm.sgeo",
            "library/models/Door panel - glazed.sgeo",
            "modeller/examples/sunflower.sgeo",
        ):
            shutil.copy(
                Path(os.environ["SPADRA_ROOT"]) / relative, self.root / "input.sgeo"
            )
            t = time.perf_counter()
            h = self.d.inspect_file("input.sgeo", adopt=True)
            imported = time.perf_counter() - t
            a, r = self.d.compile(h)
            w, ids = a.instantiate()
            self.assertEqual(len(ids), len(a.info.objects))
            self.assertEqual(len(w.snapshot().poses), len(ids) + len(a.meshes))
            t = time.perf_counter()
            again, cached = self.d.compile(h)
            self.assertTrue(cached.hit)
            self.assertEqual(a.index, again.index)
            print(
                relative,
                h.size,
                r.compiled_size,
                imported,
                r.validation_ns / 1e9,
                r.compilation_ns / 1e9,
                time.perf_counter() - t,
                psutil.Process(self.d.worker.process.pid).memory_info().rss,
                flush=True,
            )

    def test_dependency_and_expansion(self):
        from zipfile import ZIP_DEFLATED, ZipFile
        from slai_engine.assets.compiler import key
        from slai_engine.geometry.document_client import DocumentPort
        from slai_engine.utils.engine_helpers import digest

        with ZipFile(
            self.root / "oversize.sgeo", "w", compression=ZIP_DEFLATED
        ) as archive:
            archive.writestr(
                "mimetype", b"application/x-slai-sgeo+zip", compress_type=0
            )
            archive.writestr("manifest.json", b"{}")
            with archive.open("scene.json", "w") as output:
                for _ in range(33):
                    output.write(bytes(1 << 20))
        with self.assertRaises(EngineError):
            self.d.inspect_file("oversize.sgeo")
        a, b = [self.d.inspect_file(f"paint{red}.sgeo") for red in (30, 220)]
        self.assertEqual(
            (a.document, a.revision, a.objects), (b.document, b.revision, b.objects)
        )
        self.assertNotEqual(a.sha256, b.sha256)
        self.assertNotEqual(
            key(a, 32, self.d.worker.hello.commit),
            key(b, 32, self.d.worker.hello.commit),
        )
        self.assertNotEqual(key(a, 32, "1" * 40), key(a, 32, "2" * 40))
        h = self.d.inspect_file("paint30.sgeo", adopt=True)
        asset, _ = self.d.compile(h)
        image = asset.index.textures[0]
        self.assertEqual(digest(asset.textures[image.id]), image.sha256)
        self.assertEqual(asset.dependencies[image.id], (image.sha256,))
        port = DocumentPort(self.d.worker)
        scope = self.d.worker.scope
        self.assertEqual(
            port.validate(scope, h, deadline_ns=time.monotonic_ns() + 10**10), h
        )
        with self.assertRaises(EngineError):
            port.validate(
                scope.model_copy(update={"run": uuid4()}),
                h,
                deadline_ns=time.monotonic_ns() + 10**10,
            )
