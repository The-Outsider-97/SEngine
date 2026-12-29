"""Drives the real window with mouse and keyboard, the native runtime and the real worker."""

import logging
import os
import secrets
import sys
import tempfile
import time
import traceback
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from unittest import mock

import numpy as np

READY = os.environ.get("SLAI_ROOT") and os.environ.get("SLAI_WORKER_PYTHON")
TOOLKIT = find_spec("PySide6") is not None and find_spec("moderngl") is not None

if TOOLKIT:
    from PySide6.QtCore import QEvent, QMimeData, QPoint, QPointF, QRect, QRectF, Qt
    from PySide6.QtGui import QDropEvent, QMouseEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QFileDialog, QInputDialog, QMessageBox, QScrollArea

    from slai_engine.assets import library
    from slai_engine.domain.contracts.asset import Collider, Component, Reparent, SetComponent, Transform
    from slai_engine.editor.launchers.editor import compose, connection, installed
    from slai_engine.editor.shell import theme
    from slai_engine.editor.shell.dialogs import ConnectionDialog
    from slai_engine.editor.shell.session import flat, world_locals
    from slai_engine.editor.viewport.viewport_host import MIME

LEFT = Qt.MouseButton.LeftButton if TOOLKIT else None
NONE = Qt.KeyboardModifier.NoModifier if TOOLKIT else None
CTRL = Qt.KeyboardModifier.ControlModifier if TOOLKIT else None


class Window:
    """One launched editor on private folders."""

    def __init__(self, base, connected=True):
        self.base = Path(base).resolve()
        self.faults, self.notes = [], []
        self.hook, sys.excepthook = sys.excepthook, self._fault
        key = self.base / "governance.key"
        if not key.exists():
            key.write_text(secrets.token_hex(32))
            key.chmod(0o600)
        link = dict(
            slai_root=Path(os.environ["SLAI_ROOT"]), worker_python=Path(os.environ["SLAI_WORKER_PYTHON"]),
            key_file=key, state_dir=self.base / "state",
        ) if connected else {}
        logging.getLogger("sengine").setLevel(logging.INFO)
        self.app, self.shell = compose(self.base / "preferences", link)
        self.session, self.view = self.shell.session, self.shell.viewport
        self.studio = self.session.studio
        self.session.noticed.connect(lambda level, text: self.notes.append((level, text)))
        self.shell.resize(1672, 941)
        self.shell.show()
        self.spin(0.2)

    def _fault(self, kind, value, trace):
        self.faults.append("".join(traceback.format_exception(kind, value, trace)))

    def front(self):
        """Act as the active window, whatever else is on the desktop."""
        QApplication.setActiveWindow(self.shell)

    def spin(self, seconds=0.03):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.app.processEvents()
            time.sleep(0.002)

    def until(self, ready, seconds=60):
        end = time.monotonic() + seconds
        while not ready():
            if self.faults or time.monotonic() > end:
                raise AssertionError(f"not reached: {self.faults} {self.notes[-3:]}")
            self.spin(0.01)
        self.spin()

    def settle(self, everything=False):
        self.until(lambda: not [j for j in self.session.queue if everything or not j.quiet])

    def create(self, *files, name="Project"):
        """A project with library files. The first one opens."""
        files = {f"assets/{f}": library.read(f) for f in files}
        self.session.create_project(self.base / name, files)
        self.until(lambda: self.session.asset is not None)
        self.settle(True)

    def named(self, name):
        return next(o for o in self.session.info.objects if o.name == name)

    def choose(self, *names):
        self.session.select([self.named(n).id for n in names])
        self.spin()

    def trigger(self, name):
        action = self.shell.actions_[name]
        if not action.isEnabled():
            raise AssertionError(f"{name} is disabled")
        action.trigger()
        self.spin()

    def key(self, key, mods=NONE, widget=None):
        self.front()
        QTest.keyClick(widget or QApplication.focusWidget() or self.shell, key, mods)
        self.spin()

    def at(self, point):
        """Widget position of a point in metres."""
        pixel, depth = self.view.camera.project(np.array(point), self.view.width(), self.view.height())
        assert depth[0] > 0
        return QPoint(*np.round(pixel[0]).astype(int))

    def drag(self, start, stop, mods=NONE, release=True, widget=None):
        widget = widget or self.view
        QTest.mousePress(widget, LEFT, mods, start)
        for t in np.linspace(0.2, 1, 5):
            spot = QPointF(start + (stop - start) * t)
            QApplication.sendEvent(widget, QMouseEvent(
                QEvent.Type.MouseMove, spot, widget.mapToGlobal(spot), Qt.MouseButton.NoButton, LEFT, mods
            ))
            self.spin(0.01)
        if release:
            QTest.mouseRelease(widget, LEFT, mods, stop)
        self.spin()

    def handle(self, name, mode):
        """A pixel on a transform handle."""
        for gizmo in self.view.gizmos():
            if gizmo.mode != mode:
                continue
            for h in gizmo.layout(self.view.camera, self.view.width(), self.view.height()):
                if h.name == name:
                    p = h.points[len(h.points) // 2] if h.kind == "ring" else h.points[0] * 0.3 + h.points[-1] * 0.7
                    return QPoint(*np.round(p).astype(int))
        raise AssertionError(f"no {name} handle")

    def close(self):
        try:
            with mock.patch.object(self.shell, "leave", lambda: self.shell.settle()):
                self.shell.close()
            self.spin(0.05)
        finally:
            logging.getLogger("sengine").removeHandler(self.shell.feed)
            self.shell.deleteLater()
            self.app.processEvents()
            sys.excepthook = self.hook


@unittest.skipUnless(TOOLKIT, "editor extra is not installed")
class EditorCase(unittest.TestCase):
    connected = True
    files = ("geometry/crate.sgeo",)

    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.w = None
        self.launch()
        if self.files and self.connected:
            self.w.create(*self.files)

    def launch(self):
        self.w = Window(self.folder, self.connected)
        self.addCleanup(self.finish)
        return self.w

    def finish(self):
        if self.w is not None:
            window, self.w = self.w, None
            window.close()
            self.assertEqual(window.faults, [])

    def errors(self):
        return [t for level, t in self.w.notes if level == "error"]

    def shot(self, name):
        folder = os.environ.get("EDITOR_SCREENSHOTS")
        if folder:
            self.w.spin(0.2)
            self.w.shell.grab().save(f"{folder}/{name}.png")


class Offline(EditorCase):
    connected, files = False, ()

    def test_start_without_worker(self):
        w = self.w
        self.assertEqual(w.shell.pages.currentIndex(), 0)
        self.assertIn("not configured", w.shell.link_note.text())
        for name in ("import", "save", "undo", "play", "move"):
            self.assertFalse(w.shell.actions_[name].isEnabled(), name)
        for name in ("training", "game", "experiment"):
            w.shell.set_workspace(name)
            self.assertFalse(any(w.shell.actions_[a].isEnabled() for a in ("run", "train", "trial", "round", "stop")))
        w.shell.set_workspace("scene")
        root = w.base / "Bare"
        w.session.create_project(root, library.template("empty"))
        w.until(lambda: w.session.project is not None)
        self.assertIn("not configured", w.shell.facts.text())
        self.assertIsNone(w.session.info)
        self.assertTrue(any("not configured" in t for _, t in w.notes))
        # A model says what is missing, instead of a capability that nobody can place.
        with mock.patch.object(ConnectionDialog, "exec", return_value=0) as asked:
            w.shell.open_document(str(library.ROOT / "geometry" / "crate.sgeo"))
        self.assertEqual(asked.call_count, 1)
        self.assertIn("SGEO files open through SLAI", self.errors()[-1])
        self.assertFalse((root / "assets" / "crate.sgeo").exists())

    def test_the_installation_is_found(self):
        base, folder = self.w.base / "install", self.w.base / "own"
        python = base / "worker" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        for place in (base / "SLAI" / "src", python.parent, base / "editor", folder / "keys"):
            place.mkdir(parents=True)
        python.touch()
        self.assertEqual(installed(folder, base / "worker"), {})
        self.assertEqual(installed(folder, base / "editor"), dict(slai_root=base / "SLAI", worker_python=python))
        key = folder / "governance.key"
        key.touch()
        self.assertEqual(installed(folder, base / "editor")["key_file"], key)
        prefs = self.w.shell.prefs
        prefs.folder, before = folder, prefs.folder
        self.addCleanup(setattr, prefs, "folder", before)
        with mock.patch.object(sys, "prefix", str(base / "editor")):
            self.assertEqual(connection(prefs, {}), [base / "SLAI", python, key, None])
            prefs.set(slai_root=str(base / "moved away"), key_file=str(python))
            self.assertEqual(connection(prefs, {}), [base / "SLAI", python, python, None])
            self.assertEqual(connection(prefs, dict(key_file=key))[2], key)
        (folder / "keys" / "governance-1.key").touch()
        self.assertNotIn("key_file", installed(folder, base / "editor"), "two keys, and no way to tell which")

    def test_layouts(self):
        w = self.w
        shell = w.shell
        shell.docks["properties"].hide()
        shell.resizeDocks([shell.docks["outliner"]], [420], Qt.Orientation.Horizontal)
        w.spin()
        width = shell.docks["outliner"].width()
        shell.set_workspace("simulation")
        w.spin()
        self.assertTrue(shell.docks["properties"].isVisible())
        self.assertTrue(shell.docks["scenario"].isVisible())
        shell.docks["scenario"].setFloating(True)
        w.spin()
        self.finish()
        w = self.launch()
        shell = w.shell
        self.assertEqual(shell.workspace.name, "simulation")
        self.assertTrue(shell.docks["scenario"].isFloating())
        shell.set_workspace("scene")
        w.spin()
        self.assertFalse(shell.docks["properties"].isVisible())
        self.assertLess(abs(shell.docks["outliner"].width() - width), 12, (shell.docks["outliner"].width(), width))
        self.assertFalse(shell.docks["scenario"].isVisible())
        shell.reset_layout()
        w.spin()
        self.assertTrue(shell.docks["properties"].isVisible())
        self.assertTrue(shell.tabifiedDockWidgets(shell.docks["assets"]))
        shell.toggle_large()
        w.spin()
        self.assertFalse(any(d.isVisible() for d in shell.docks.values()))
        shell.toggle_large()
        w.spin()
        self.assertTrue(shell.docks["outliner"].isVisible())

    def test_no_leftover_tab_bars(self):
        """Coming back to a workspace once left the previous one's tabs on top of the panels."""
        shell = self.w.shell

        def shown():
            self.w.spin(0.2)
            return [[b.tabText(i) for i in range(b.count())] for b in shell._panel_bars()
                    if b.isVisible() and b.count()]

        names = tuple(shell.tabs)
        first = {}
        for name in names:
            shell.set_workspace(name)
            first[name] = shown()
            self.assertEqual(len(first[name]), 1, (name, first[name]))
        for name in names * 2:
            shell.set_workspace(name)
            self.assertEqual(shown(), first[name], name)
        shell.toggle_large()
        self.assertEqual(shown(), [])
        shell.toggle_large()
        self.assertEqual(shown(), first[names[-1]])

    def test_window(self):
        w = self.w
        shell = w.shell
        shell.showMaximized()
        w.spin(0.4)
        area = shell.screen().availableGeometry()
        self.assertTrue(shell.isMaximized())
        self.assertTrue(area.adjusted(-2, -2, 2, 2).contains(shell.geometry()), (area, shell.geometry()))
        shell.showNormal()
        w.spin(0.4)
        self.assertEqual((shell.width(), shell.height()), (1672, 941))
        shell.resize(shell.minimumSize())
        w.spin(0.1)
        for name in ("scene", "rigging", "simulation"):
            w.key({"scene": Qt.Key.Key_1, "rigging": Qt.Key.Key_2, "simulation": Qt.Key.Key_3}[name], CTRL)
            self.assertEqual(shell.workspace.name, name)
            self.assertGreaterEqual(shell.viewport.width(), 320)

    def test_logo(self):
        """The packaged logo reaches the window and the taskbar in every size Windows asks for."""
        icon = self.w.shell.windowIcon()
        self.assertEqual({16, 32, 48, 256} - {s.width() for s in icon.availableSizes()}, set())
        for dark in (False, True):
            image = theme.logo(dark).pixmap(48, 48).toImage()
            solid = [image.pixelColor(x, y) for x in range(48) for y in range(48)
                     if image.pixelColor(x, y).alpha() > 200]
            self.assertGreater(len(solid), 300)
            yellow = np.mean([c.redF() - c.blueF() for c in solid])
            (self.assertLess if dark else self.assertGreater)(yellow, 0.3)

    def test_accessible_controls(self):
        """Every control that takes focus has a name for screen readers."""
        from PySide6.QtWidgets import QAbstractButton, QAbstractSpinBox, QComboBox, QLineEdit

        missing = []
        for kind in (QAbstractButton, QAbstractSpinBox, QComboBox, QLineEdit):
            for widget in self.w.shell.findChildren(kind):
                inner = widget.parent() is not None and isinstance(widget.parent(), (QAbstractSpinBox, QComboBox, QLineEdit))
                if inner or widget.objectName().startswith("qt_") or widget.objectName().startswith("Scroll"):
                    continue
                if not (widget.accessibleName() or (isinstance(widget, QAbstractButton) and widget.text())):
                    missing.append(f"{type(widget).__name__} {widget.objectName()} in {type(widget.parent()).__name__}")
        self.assertEqual(missing, [])


@unittest.skipUnless(READY, "needs the SLAI worker environment")
class FirstStart(EditorCase):
    """Started without arguments, as an operator does. The other tests hand over the connection."""

    connected, files = False, ()

    def fill(self, dialog):
        dialog.root.text.setText(os.environ["SLAI_ROOT"])
        dialog.python.text.setText(os.environ["SLAI_WORKER_PYTHON"])
        dialog.create_key()
        dialog.finish()
        self.asked += 1
        return dialog.result()

    def test_a_model_opens_after_one_question(self):
        w, self.asked = self.w, 0
        w.session.create_project(w.base / "First", library.template("empty"))
        w.until(lambda: w.session.project is not None)
        model = w.base / "outside.sgeo"
        model.write_bytes(library.read("geometry/crate.sgeo"))
        with mock.patch.object(ConnectionDialog, "exec", lambda dialog: self.fill(dialog)):
            w.shell.open_document(str(model))
            w.settle(True)
        self.assertEqual((w.session.path, self.asked), ("assets/outside.sgeo", 1))
        self.assertEqual(self.errors(), [])
        self.finish()
        w = self.launch()  # the answer is remembered
        self.assertIsNone(w.session.link.missing())
        w.shell.open_project(w.base / "First")
        w.until(lambda: w.session.asset is not None)
        w.settle(True)
        self.assertEqual(w.session.path, "assets/outside.sgeo")
        self.assertEqual(self.errors(), [])


@unittest.skipUnless(READY, "real SLAI worker is not configured")
class Editing(EditorCase):
    def test_gizmo_is_one_edit(self):
        w, s = self.w, self.w.session
        w.view.home()
        w.spin()
        crate = w.named("Crate")
        QTest.mouseClick(w.view, LEFT, NONE, w.at((0.0, 0.0, 0.2)))
        w.spin()
        self.assertEqual(s.selection, (crate.id,))
        self.assertEqual([i.text(0) for i in w.shell.outliner.tree.selectedItems()], ["Crate"])
        self.assertEqual(w.shell.properties.name.name.text(), "Crate")
        w.key(Qt.Key.Key_W)
        self.assertEqual(w.view.tool, "move")
        revision, start = s.info.revision, w.handle("x", "move")
        # Escape drops the gesture.
        w.drag(start, start + QPoint(60, 0), release=False)
        self.assertTrue(s.overrides)
        w.key(Qt.Key.Key_Escape)
        QTest.mouseRelease(w.view, LEFT, NONE, start)
        w.settle()
        self.assertEqual((s.info.revision, s.overrides), (revision, {}))
        self.assertFalse(s.can("undo"))
        # One drag is one revision and one undo step, along one axis only.
        w.drag(start, start + QPoint(70, 6))
        shown = w.shell.properties.transform.position.exact()
        self.assertGreater(shown[0], 0.05)
        w.settle()
        moved = np.reshape(w.named("Crate").local, (4, 4))[:3, 3]
        self.assertEqual(s.info.revision, revision + 1)
        self.assertEqual(len(s.documents.history.undo), 1)
        np.testing.assert_allclose(moved, shown, atol=1e-9)
        np.testing.assert_allclose(moved[1:], 0, atol=1e-9)
        self.assertTrue(s.dirty)
        w.key(Qt.Key.Key_Z, CTRL)
        w.settle()
        np.testing.assert_allclose(np.reshape(w.named("Crate").local, (4, 4))[:3, 3], 0)
        self.assertFalse(w.shell.actions_["undo"].isEnabled())
        w.key(Qt.Key.Key_Y, CTRL)
        w.settle()
        np.testing.assert_allclose(np.reshape(w.named("Crate").local, (4, 4))[:3, 3], moved)
        # Snapped rotation and uniform scale.
        w.key(Qt.Key.Key_E)
        start = w.handle("z", "rotate")
        w.drag(start, start + QPoint(-60, 10), CTRL)
        w.settle()
        angle = w.shell.properties.transform.rotation.exact()
        self.assertGreater(abs(angle[2]), 4)
        self.assertAlmostEqual(angle[2] / 5, round(angle[2] / 5), places=6)
        w.key(Qt.Key.Key_R)
        start = w.at(s.world_of(crate.id)[:3, 3])
        w.drag(start, start + QPoint(50, 0))
        w.settle()
        scale = w.shell.properties.transform.scale.exact()
        self.assertGreater(scale[0], 1.1)
        np.testing.assert_allclose(scale, scale[0], atol=1e-9)
        self.assertEqual(self.errors(), [])

    def test_fields_and_components(self):
        w, s = self.w, self.w.session
        w.choose("Crate")
        box = w.shell.properties.transform.position.boxes[1]
        box.setFocus()
        box.lineEdit().selectAll()
        QTest.keyClicks(box, "1.2345")
        w.key(Qt.Key.Key_Return, widget=box)
        w.settle()
        self.assertAlmostEqual(np.reshape(w.named("Crate").local, (4, 4))[1, 3], 1.234, delta=0.002)
        self.assertEqual(len(s.documents.history.undo), 1)
        name = w.shell.properties.name.name
        name.setFocus()
        name.selectAll()
        QTest.keyClicks(name, "Heavy crate")
        w.key(Qt.Key.Key_Return, widget=name)
        w.settle()
        w.named("Heavy crate")
        w.shell.set_workspace("simulation")
        w.shell.properties.body_.mass.setValue(7.5)
        w.shell.properties.body_.friction.setValue(0.9)
        w.settle()
        body = w.named("Heavy crate").component.body
        self.assertEqual((body.mass, body.friction, body.dynamic), (7.5, 0.9, True))
        w.shell.properties.collider.choose("sphere")
        w.settle()
        self.assertEqual(w.named("Heavy crate").component.collider.type, "sphere")
        # A body without a collider is refused with a reason.
        w.shell.properties.collider.choose(None)
        self.assertIn("needs a collider", w.notes[-1][1])
        w.shell.set_workspace("scene")
        section = w.shell.properties.material
        old = section.rows[0][2]
        other = next(m.id for m in s.info.materials if m.id != old)
        parts = list(section.used[old])
        section.assign(0, other)
        w.settle()
        self.assertEqual({s.object(o).material for o in parts}, {other})
        self.assertEqual(self.errors(), [])

    def test_looking_at_an_object_changes_nothing(self):
        """The fields show few digits for round numbers. That once rewrote a light body when it was selected."""
        w, s = self.w, self.w.session
        w.choose("Crate")
        w.shell.set_workspace("simulation")
        body = w.shell.properties.body_
        for mass, friction in ((0.01, 0.55), (0.0126, 0.125), (12.0, 1.0)):
            with self.subTest(mass=mass):
                w.choose("Crate")
                body.mass.setValue(1.0)
                w.settle()
                body.change("Physics", mass=mass, friction=friction)
                w.settle()
                before, undo = s.info.revision, len(s.documents.history.undo)
                others = s.info.objects if mass == 0.01 else ()
                for other in (*others, w.named("Crate")):
                    for workspace in ("scene", "rigging", "simulation"):
                        s.select([other.id])
                        w.shell.set_workspace(workspace)
                        w.spin()
                w.choose("Crate")
                w.settle()
                now = w.named("Crate").component.body
                self.assertEqual((now.mass, now.friction), (mass, friction))
                self.assertEqual((s.info.revision, len(s.documents.history.undo)), (before, undo))
                self.assertAlmostEqual(body.mass.value(), mass, delta=0.0005)
        self.assertEqual(self.errors(), [])

    def test_hierarchy_and_assets(self):
        w, s = self.w, self.w.session
        out = w.shell.outliner
        out.add("box")
        w.settle()
        box = w.named("Box")
        self.assertEqual(s.selection, (box.id,))
        self.assertIn(box.id, s.asset.buffers)
        item = out.items[box.id]
        w.front()
        out.rename()
        w.spin()
        editor = QApplication.focusWidget()
        editor.selectAll()
        QTest.keyClicks(editor, "Part")
        w.key(Qt.Key.Key_Return, widget=editor)
        w.settle()
        self.assertEqual(s.object(box.id).name, "Part")
        world = s.world_of(box.id).copy()
        crate = w.named("Crate")
        s.select((box.id,))
        out.move(crate.id)
        w.settle()
        self.assertEqual(s.object(box.id).parent, crate.id)
        np.testing.assert_allclose(s.world_of(box.id), world, atol=1e-9)
        s.select((crate.id,))
        before = s.info.revision
        out.move(box.id)
        w.settle()
        self.assertEqual(s.info.revision, before)
        self.assertIn("own branch", w.notes[-1][1])
        s.select((box.id,))
        out.duplicate()
        w.settle()
        self.assertEqual(sum(o.name.startswith("Part") for o in s.info.objects), 2)
        count = len(s.info.objects)
        s.select((crate.id,))
        w.trigger("delete")
        w.settle()
        self.assertNotIn(crate.id, [o.id for o in s.info.objects])
        self.assertEqual(s.selection, ())
        w.trigger("undo")
        w.settle()
        self.assertEqual(len(s.info.objects), count)
        # Dropping an asset adds a copy where the pointer meets the ground.
        spot = w.at((1.0, 0.3, 0.0))
        data = QMimeData()
        data.setData(MIME, b"assets/geometry/crate.sgeo")
        w.view.dropEvent(QDropEvent(QPointF(spot), Qt.DropAction.CopyAction, data, LEFT, NONE, QEvent.Type.Drop))
        w.settle()
        added = s.object(s.selection[0])
        self.assertEqual(added.source.name, "crate.sgeo")
        np.testing.assert_allclose(s.world_of(added.id)[:3, 3], (1.0, 0.3, 0.0), atol=0.02)
        out.search.show()
        out.search.setText("bolts")
        self.assertTrue(all(i.isHidden() != ("bolts" in i.text(0).lower()) or i.childCount()
                            for i in out.items.values()))
        self.assertIsNotNone(item)
        self.assertEqual(self.errors(), [])

    def test_save_reopen_recover(self):
        w, s = self.w, self.w.session
        root = s.project.root
        w.choose("Crate")
        path = root / s.path
        original = path.read_bytes()
        w.shell.properties.name.name.setText("Saved crate")
        w.shell.properties.name.name.setModified(True)
        w.shell.properties.name.commit()
        w.settle()
        self.assertEqual(path.read_bytes(), original)
        self.assertIn("Unsaved", w.shell.title.state.text())
        w.trigger("save")
        w.settle()
        self.assertFalse(s.dirty)
        saved = path.read_bytes()
        self.assertNotEqual(saved, original)
        w.shell.outliner.add("sphere")
        w.settle()
        self.assertTrue(s.dirty)
        self.finish()  # closed without saving
        self.assertEqual(path.read_bytes(), saved)
        w = self.launch()
        w.session.open_project(root)
        w.until(lambda: w.session.asset is not None)
        self.assertTrue(any("Recovered" in t for _, t in w.notes))
        w.named("Sphere")
        w.named("Saved crate")
        self.assertTrue(w.session.dirty)
        w.trigger("save")
        w.settle()
        self.assertFalse(w.session.dirty)
        # A file that changed elsewhere is never replaced silently.
        path.write_bytes(original[:-1] + bytes((original[-1] ^ 1,)))
        w.shell.outliner.add("group")
        w.settle()
        w.trigger("save")
        w.settle()
        self.assertTrue(w.session.dirty)
        self.assertTrue(self.errors())

    def test_closing_with_changes(self):
        w, s = self.w, self.w.session
        w.shell.outliner.add("group")
        w.settle()
        for role, answer in ((QMessageBox.StandardButton.Cancel, False),):
            def press(box, role=role):
                box.button(role).click()
                return 0

            with mock.patch.object(QMessageBox, "exec", press), mock.patch.object(
                QMessageBox, "clickedButton", lambda box, role=role: box.button(role)
            ):
                self.assertIs(w.shell.leave(), answer)
        self.assertTrue(s.dirty)

        def save(box):
            return next(b for b in box.buttons() if b.text() == "Save")

        with mock.patch.object(QMessageBox, "exec", lambda box: 0), mock.patch.object(
            QMessageBox, "clickedButton", save
        ):
            self.assertTrue(w.shell.leave())
        self.assertFalse(s.dirty)

    def test_measure(self):
        w = self.w
        w.view.home()
        w.spin()
        w.shell.properties.spatial.measure.click()
        a, b = w.at((-0.2, -0.2, 0.2)), w.at((0.2, -0.2, 0.2))
        spots = [w.view.surface(p.x(), p.y()) for p in (a, b)]
        for p in (a, b):
            QTest.mouseClick(w.view, LEFT, NONE, p)
        w.settle()
        text = w.shell.properties.spatial.result.text()
        self.assertAlmostEqual(float(text.split(" ")[0]), np.linalg.norm(np.subtract(*spots)), delta=6e-4)
        self.assertIn("spatial", text.lower())

    def test_a_clearance_is_suggested_accepted_and_undone(self):
        """One suggestion, one move, one undo. A suggestion for an earlier revision does nothing."""
        w, s = self.w, self.w.session
        w.shell.outliner.add("box")
        w.settle()
        box, section = s.selection[-1], w.shell.properties.spatial
        world = s.world_of(box).copy()
        world[:3, 3] = s.worlds()[0][1][:3, 3]  # right on the crate
        s.edit("Move", [Transform(op="transform", id=box, value=flat(world_locals(s.info, s.worlds()[0], {box: world})[box]))])
        w.settle()
        section.wanted.setValue(0.05)
        section.near.click()
        w.settle()
        self.assertIn("may touch", section.found.text())
        self.assertIn("SpatialAgent", section.found.text())
        self.assertIn(f"Revision {s.info.revision}", section.found.text())
        self.assertFalse(section.move.isHidden())
        stale, start = section.suggestion, s.world_of(box).copy()
        self.shot("clearance")
        section.move.click()
        w.settle()
        np.testing.assert_allclose(s.world_of(box)[:3, 3] - start[:3, 3], stale.move, atol=1e-9)
        self.assertTrue(section.move.isHidden())
        section.near.click()
        w.settle()
        self.assertIn("at least 0.05 m away", section.found.text())
        self.assertTrue(section.move.isHidden())
        before = s.info.revision
        self.assertFalse(s.accept(stale))
        self.assertEqual(s.info.revision, before)
        self.assertIn("Check the clearance again", w.notes[-1][1])
        w.trigger("undo")
        w.settle()
        np.testing.assert_allclose(s.world_of(box), start, atol=1e-9)
        self.assertEqual(self.errors(), [])

    def test_worker_failure_and_cancel(self):
        w, s = self.w, self.w.session
        before = s.info
        w.choose("Crate")
        s.worker.process.kill()
        w.until(lambda: "stopped" in w.shell.facts.text())
        self.assertEqual(s.worker_state()[0], "error")
        # The next operation starts the worker again, once. After that the operator decides.
        w.shell.outliner.duplicate()
        w.settle()
        self.assertEqual((s.info.revision, self.errors()), (before.revision + 1, []))
        before = s.info
        s.worker.process.kill()
        w.until(lambda: "stopped" in w.shell.facts.text())
        w.shell.outliner.duplicate()
        w.settle()
        self.assertTrue(self.errors())
        self.assertEqual(s.info.sha256, before.sha256)
        w.trigger("restart")
        w.settle()
        self.assertEqual(s.worker_state(), ("on", "Spatial"))
        w.shell.outliner.duplicate()
        w.settle()
        self.assertEqual(s.info.revision, before.revision + 1)
        # Cancel while SLAI works. The document is either unchanged or fully updated.
        known = {s.info.sha256}
        w.shell.outliner.duplicate()
        w.until(lambda: s.worker.busy.locked())
        w.trigger("cancel")
        w.settle(True)
        w.until(lambda: s.pending == 0 and s.worker_state()[0] == "on")
        self.assertIn(s.info.sha256, known | {s.documents.latest[0].reference.sha256})
        self.assertEqual(s.info.sha256, s.handle_now().reference.sha256)
        w.shell.outliner.duplicate()
        w.settle()
        self.assertEqual(s.info.sha256, s.handle_now().reference.sha256)


@unittest.skipUnless(READY, "real SLAI worker is not configured")
class Rigging(EditorCase):
    files = ("rigs/robot_arm.sgeo",)

    def setUp(self):
        super().setUp()
        self.w.shell.set_workspace("rigging")
        self.w.view.frame(())
        self.w.spin()

    def track(self, name):
        s = self.w.session
        oid = self.w.named(name).id
        return next(i for i, t in enumerate(s.clip.tracks) if t.object == oid)

    def test_joint_pose_and_keys(self):
        w, s = self.w, self.w.session
        elbow = w.named("Elbow")
        s.seek(1.0)
        QTest.mouseClick(w.view, LEFT, NONE, w.at(s.world_of(elbow.id)[:3, 3]))
        w.spin()
        self.assertEqual(s.selection, (elbow.id,))
        before = [k.value[0] for k in s.clip.tracks[self.track("Elbow")].keys]
        start = w.handle("z", "rotate")
        w.drag(start, start + QPoint(20, 40))
        value = s.joint_value(elbow.id)
        w.settle()
        after = [k.value[0] for k in s.clip.tracks[self.track("Elbow")].keys]
        self.assertGreater(abs(after[1] - before[1]), 0.05)
        self.assertAlmostEqual(after[1], value, places=9)
        self.assertEqual(before[:1] + before[2:], after[:1] + after[2:])
        # The limit holds.
        limit = w.shell.properties.limits.upper.boxes[2]
        w.shell.properties.joint.pose(120)
        limit.setValue(90)
        self.assertIn("outside the new limits", w.notes[-1][1])
        self.assertAlmostEqual(limit.value(), 135)
        w.shell.properties.joint.pose(60)
        limit.setValue(90)
        w.settle()
        joint = next(j for j in s.info.rig.joints if j.object == elbow.id)
        self.assertAlmostEqual(np.degrees(joint.upper), 90, places=6)
        self.assertLessEqual(s.joint_value(elbow.id), joint.upper + 1e-9)
        # SLAI evaluates the same pose as the native player.
        s.seek(1.4)
        shown, _, _ = s.worlds()
        reference = s.documents.evaluate(s.handle_now(), 1.4)
        for i, obj in enumerate(s.info.objects):
            np.testing.assert_allclose(shown[i], np.reshape(reference[obj.id][0], (4, 4)), atol=1e-9)
        self.assertEqual(self.errors(), [])

    def test_reach_poses_the_whole_arm(self):
        w, s = self.w, self.w.session
        palm = w.named("Palm")
        s.seek(1.0)
        w.choose("Palm")
        joints = [s.object(j.object).name for j in s.chain(palm.id)]
        self.assertEqual(joints[:2], ["Wrist", "Elbow"])
        frame = s.object(palm.id).local
        start = s.world_of(palm.id)[:3, 3].copy()
        w.view.set_tool("select")
        w.trigger("reach")
        self.assertTrue(w.view.reaching)
        handle = w.handle("x", "move")
        undo = len(s.documents.history.undo)
        w.drag(handle, handle + QPoint(-30, 12))
        shown = s.world_of(palm.id)[:3, 3].copy()
        w.settle()
        self.assertGreater(np.linalg.norm(shown - start), 0.03)
        np.testing.assert_allclose(s.world_of(palm.id)[:3, 3], shown, atol=1e-6)
        self.assertEqual(s.object(palm.id).local, frame, "the part itself was not moved")
        self.assertEqual(len(s.documents.history.undo), undo + 1, "one drag is one step")
        # The same by numbers, and a point that no pose reaches.
        w.shell.properties.reach.at.boxes[2].setValue(float(shown[2]) + 0.05)
        w.settle()
        self.assertAlmostEqual(s.world_of(palm.id)[2, 3], round(float(shown[2]) + 0.05, 3), places=3)
        w.shell.properties.reach.at.boxes[2].setValue(9.0)
        w.settle()
        self.assertIn("closest pose", w.notes[-1][1])
        for j in s.info.rig.joints:
            self.assertTrue(j.lower - 1e-9 <= s.joint_value(j.object) <= j.upper + 1e-9)
        w.trigger("reach")
        self.assertFalse(w.view.reaching)
        self.assertEqual(self.errors(), [])

    def test_timeline(self):
        w, s = self.w, self.w.session
        t = w.shell.timeline.tracks
        track = self.track("Elbow")
        row = next(i for i, r in enumerate(t.rows()) if track in r[1])
        y = 52 + 34 * row + 17
        times = lambda: [k.time for k in s.clip.tracks[self.track("Elbow")].keys]  # noqa: E731
        self.assertEqual(times(), [0, 1, 2, 4])
        w.drag(QPoint(round(t.x_of(1.0)), y), QPoint(round(t.x_of(1.5)), y), widget=t)
        w.settle()
        self.assertEqual(times(), [0, 1.5, 2, 4])
        self.assertEqual(len(s.documents.history.undo), 1)
        QTest.mouseDClick(t, LEFT, NONE, QPoint(round(t.x_of(3.0)), y))
        w.settle()
        self.assertEqual(times(), [0, 1.5, 2, 3, 4])
        QTest.mouseClick(t, LEFT, NONE, QPoint(round(t.x_of(3.0)), y))
        w.key(Qt.Key.Key_Delete, widget=t)
        w.settle()
        self.assertEqual(times(), [0, 1.5, 2, 4])
        w.trigger("undo")
        w.settle()
        self.assertEqual(times(), [0, 1.5, 2, 3, 4])
        t.interpolate([self.track("Elbow")], "cubic")
        w.settle()
        self.assertEqual(s.clip.tracks[self.track("Elbow")].interpolation, "cubic")
        # Scrub, then play in real time.
        w.drag(QPoint(round(t.x_of(0.5)), 40), QPoint(round(t.x_of(2.0)), 40), widget=t)
        self.assertEqual(s.time, 2.0)
        w.key(Qt.Key.Key_Space)
        began, at = time.monotonic(), s.time
        w.spin(0.6)
        self.assertAlmostEqual(s.time - at, time.monotonic() - began, delta=0.12)
        w.key(Qt.Key.Key_Space)
        self.assertIsNone(s.playing)
        self.assertEqual(self.errors(), [])

    def test_joints_and_clips(self):
        w, s = self.w, self.w.session
        w.choose("Wrist")
        p = w.shell.properties
        p.joint.choose("prismatic")
        w.settle()
        joint = next(j for j in s.info.rig.joints if j.object == w.named("Wrist").id)
        self.assertEqual(joint.kind, "prismatic")
        self.assertFalse(any(t.object == joint.object for c in s.info.rig.clips for t in c.tracks))
        p.joint.change("Joint axis", axis=(1.0, 0.0, 0.0))
        w.settle()
        p.clip.create()
        w.settle()
        self.assertEqual((s.clip.name, s.clip.tracks), ("Clip", ()))
        s.seek(1.0)
        w.key(Qt.Key.Key_K)
        w.settle()
        s.seek(2.0)
        p.joint.pose(0.05)
        w.settle()
        keys = s.clip.tracks[0].keys
        self.assertEqual([k.time for k in keys], [1.0, 2.0])
        self.assertAlmostEqual(keys[1].value[0] * s.unit, 0.05)
        p.clip.change("Clip duration", duration=1.5)  # would cut a key
        self.assertIn("outside the new range", w.notes[-1][1])
        p.clip.remove()
        w.settle()
        self.assertEqual(len(s.info.rig.clips), 2)
        p.joint.choose(None)
        w.settle()
        self.assertNotIn(joint.object, [j.object for j in s.info.rig.joints])
        self.assertEqual(self.errors(), [])


@unittest.skipUnless(READY, "real SLAI worker is not configured")
class Preview(EditorCase):
    files = ("environments/test_cell.sgeo",)

    def test_selection_becomes_a_reusable_asset(self):
        """A rigged arm is stored with its joints and clips, and works again in another scene."""
        w, s = self.w, self.w.session
        w.choose("Robot Arm")
        before = (s.info, s.handle, s.path)
        with mock.patch.object(QInputDialog, "getText", return_value=("assets/my_arm", True)):
            w.trigger("keep_part")
            w.settle(True)
            self.assertEqual((s.info, s.handle, s.path), before, "the open scene does not change")
            w.trigger("keep_part")  # an existing file is never replaced
        self.assertIn("Save selection as asset", w.shell.notice.text())
        s.open_document("assets/my_arm.sgeo")
        w.until(lambda: s.path == "assets/my_arm.sgeo")
        names = {o.name for o in s.info.objects}
        self.assertTrue({"Robot Arm", "Shoulder", "Palm"} <= names)
        self.assertNotIn("Crate", names)
        root, = (o for o in s.info.objects if o.parent is None)
        self.assertEqual(root.name, "Robot Arm")
        np.testing.assert_allclose(s.world_of(root.id)[:3, 3], 0, atol=1e-9)
        self.assertEqual(len(s.info.rig.joints), len(before[0].rig.joints))
        self.assertTrue(any(c.tracks for c in s.info.rig.clips))
        s.open_document(before[2])
        w.until(lambda: s.path == before[2])
        w.shell.place("assets/my_arm.sgeo", (2.0, 1.0, 0.5))
        w.settle(True)
        self.assertEqual(len(s.info.rig.joints), 2 * len(before[0].rig.joints))
        self.assertEqual(self.errors(), [])

    def test_every_scenario_setting_has_its_place(self):
        """All rows at once in a low window: none covers another, and each can be scrolled to."""
        w = self.w
        w.shell.set_workspace("simulation")
        panel = w.shell.scenario
        panel.change(scenario="articulated", air=True)
        panel.more.set_open(True)
        w.spin(0.2)
        area = panel.findChild(QScrollArea)
        fields = (panel.action, panel.duration, panel.go, panel.about, panel.kind, panel.motors, panel.gravity, panel.grip,
                  panel.air, panel.wind, panel.wind_angle, panel.seed, panel.rate, panel.after)
        places = [QRect(f.mapTo(area.widget(), QPoint(0, 0)), f.size()) for f in fields]
        for f, place, following in zip(fields, places, (*places[1:], None)):
            self.assertGreaterEqual(place.height(), f.minimumSizeHint().height(), f.accessibleName())
            if following is not None:
                self.assertLess(place.bottom(), following.top(), f.accessibleName())
        text = places[fields.index(panel.about)]
        self.assertGreaterEqual(text.height(), panel.about.heightForWidth(text.width()), "the text is complete")
        self.assertLessEqual(area.widget().minimumSizeHint().width(), area.viewport().width(), "nothing is cut off")
        self.shot("scenario")
        area.ensureWidgetVisible(panel.wind_angle)
        w.spin(0.1)
        self.assertTrue(area.viewport().rect().contains(panel.wind_angle.mapTo(area.viewport(), panel.wind_angle.rect().center())))
        self.shot("scenario-end")

    def test_anybody_can_simulate(self):
        """Open the tab, press the one button, choose something else, look again. No setting has to be found."""
        w, s = self.w, self.w.session
        w.shell.set_workspace("simulation")
        panel = w.shell.scenario
        self.assertEqual(s.run_settings.scenario, "auto")
        self.assertIn("Run", w.shell.banner.text())
        self.assertTrue(panel.go.isVisible())
        self.assertTrue(w.shell.rect().contains(panel.go.mapTo(w.shell, panel.go.rect().center())))
        self.assertEqual(panel.go.text(), "Run")
        far = w.view.camera = replace(w.view.camera, target=(500.0, 0.0, 0.0))
        QTest.mouseClick(panel.go, LEFT)
        w.until(lambda: s.run is not None and s.run_tick >= 10)
        self.assertNotEqual(w.view.camera.target, far.target, "the camera goes to what moves")
        self.assertEqual(panel.go.text(), "Pause")
        first, values = s.run, [panel.action.itemData(i) for i in range(panel.action.count())]
        self.assertGreater(len(values), 1)
        panel.action.chosen.emit(next(v for v in values if v != s.settled().action))
        w.until(lambda: s.run not in (None, first) and s.run_tick >= 10)  # it goes on with the new choice
        QTest.mouseClick(panel.go, LEFT)
        self.assertIsNone(s.playing)
        self.assertEqual(panel.go.text(), "Continue")
        QTest.mouseClick(panel.go, LEFT)
        w.until(lambda: s.playing is None, 20)
        self.assertEqual(panel.go.text(), "Play again")
        self.shot("simulate")
        self.assertEqual(self.errors(), [])

    def test_a_run_that_cannot_start_says_what_to_do(self):
        """The reason stands over the view, the status tells the truth and one button solves it."""
        w, s = self.w, self.w.session
        w.shell.set_workspace("simulation")
        top, crate = w.named("Pedestal").id, w.named("Crate").id
        solid = Component(collider=Collider(type="box"))
        s.edit("On the crate", [Reparent(op="reparent", id=top, value=crate), SetComponent(op="component", id=top, value=solid)])
        w.settle(True)
        w.shell.scenario.change(scenario="rigid-body")
        w.trigger("run")
        w.until(lambda: s.trouble is not None)
        card = w.shell.card
        self.assertTrue(card.isVisible())
        self.assertIn("cannot run", w.shell.facts.text())
        self.assertNotIn("ready", w.shell.facts.text())
        self.shot("trouble")
        QTest.mouseClick(card.fix, LEFT)
        w.until(lambda: s.run is not None and s.run_tick >= 10)
        self.assertFalse(card.isVisible())
        self.assertEqual(s.run_settings.scenario, "auto")
        self.assertEqual(w.shell.notice.text(), "")
        w.trigger("stop")
        # Nothing can move: the button gives the chosen object a body, as one step that can be undone.
        s.edit("Bare", [SetComponent(op="component", id=o.id, value=None) for o in s.info.objects if o.component])
        w.settle(True)
        s.select(())
        w.trigger("run")
        w.until(lambda: s.trouble is not None)
        self.assertFalse(card.fix.isVisible())
        part = next(o.id for o in s.info.objects if o.id in s.asset.buffers)
        s.select((part,))
        w.spin()
        self.assertTrue(card.fix.isVisible())
        QTest.mouseClick(card.fix, LEFT)
        w.settle(True)
        self.assertTrue(s.object(part).component.body.dynamic)
        self.assertFalse(card.isVisible())
        w.trigger("run")
        w.until(lambda: s.run is not None and s.run_tick >= 10)

    def test_values_in_the_viewport_do_not_cover_each_other(self):
        """Two feet on the ground seen from far away: every value stays readable."""
        from slai_engine.editor.viewport import viewport_host
        crowd = [QRectF(100 + 7 * i, 200 + 3 * (i % 4), 60, 22) for i in range(11)] + [QRectF(400, 200, 60, 22)]
        moved = viewport_host.apart(crowd)
        self.assertEqual((moved[0], moved[-1]), (crowd[0], crowd[-1]), "what has room stays")
        for i, box in enumerate(moved):
            self.assertEqual(box.x(), crowd[i].x())
            self.assertFalse(any(box.intersects(other) for other in moved[:i]))
        w, s = self.w, self.w.session
        w.shell.set_workspace("simulation")
        w.shell.scenario.change(scenario="rigid-body")
        w.trigger("forces")
        w.trigger("run")
        w.until(lambda: s.run_tick >= 60)
        w.trigger("pause")
        w.view.camera = replace(w.view.camera, distance=4 * w.view.camera.distance)
        w.view.update()
        drawn = []
        with mock.patch.object(viewport_host, "label", side_effect=lambda p, x, y, text: drawn.append(
                (viewport_host.badge(p, x, y, text), text))):
            w.shell.viewport.overlay.grab()
        values = [box for box, text in drawn if text.endswith(" N")]
        self.assertEqual(len(values), 3)
        for i, box in enumerate(values):
            self.assertFalse(any(box.intersects(other) for other in values[:i]))
        self.shot("values")

    def test_scene_and_thumbnails(self):
        w, s = self.w, self.w.session
        image = w.view.grabFramebuffer()
        self.assertGreater(image.width(), 800)
        colours = {image.pixel(x, y) for x in range(0, image.width(), 40) for y in range(0, image.height(), 40)}
        self.assertGreater(len(colours), 60)
        self.assertTrue(list((w.base / "preferences" / "thumbnails").glob("*.png")))
        QTest.mouseClick(w.view, LEFT, NONE, w.at(s.world_of(w.named("Crate").id)[:3, 3] + (0, 0, 0.2)))
        w.spin()
        self.assertEqual(s.selection, (w.named("Crate").id,))
        w.key(Qt.Key.Key_O)
        self.assertTrue(w.view.camera.ortho)
        QTest.mouseClick(w.view, LEFT, NONE, w.at(s.world_of(w.named("Shoulder").id)[:3, 3]))
        w.spin()
        self.assertEqual(s.selection, (w.named("Robot Arm").id,))
        for mode in ("Solid", "Wireframe", "Unlit", "Lit"):
            w.trigger(f"mode_{mode}")
            self.assertEqual(w.shell.shading.currentText(), mode)
        times = []
        for i in range(60):
            w.view.camera = w.view.camera.orbit(0.05, 0)
            w.view.grabFramebuffer()
            times.append(w.view.frame_ms)
        # 30 frames per second on a graphics card. Software drawing only has to stay usable, also on a
        # shared machine: GitHub's took 270 ms in one run and under 250 in another run of the same code.
        software = any(n in w.view.info["GL_RENDERER"].lower() for n in ("llvmpipe", "softpipe", "swrast"))
        self.assertLess(np.median(times), 400 if software else 33)

    def test_simulation(self):
        w, s = self.w, self.w.session
        w.shell.set_workspace("simulation")
        w.shell.scenario.change(scenario="rigid-body")
        w.choose("Crate")
        source = (s.info, s.handle, s.project.manifest)
        start = s.world_of(w.named("Crate").id)[:3, 3].copy()
        w.trigger("run")
        w.until(lambda: s.run_tick >= 30)
        self.assertIn("running", w.shell.facts.text())
        self.assertFalse(w.shell.properties.body_.mass.isEnabled())
        w.trigger("pause")
        tick = s.run_tick
        w.trigger("step")
        self.assertEqual(s.run_tick, tick + 1)
        moved = s.world_of(w.named("Crate").id)[:3, 3]
        self.assertGreater(np.linalg.norm(moved - start), 0.05)
        self.assertFalse(w.shell.properties.transform.position.isEnabled())
        self.assertIn("Paused", w.shell.banner.text())
        s.scrub(0)
        np.testing.assert_allclose(s.world_of(w.named("Crate").id)[:3, 3], start, atol=1e-9)
        w.trigger("run")
        w.until(lambda: s.playing is None, 20)
        self.assertEqual(s.run.tick, 240)
        self.assertIn("Finished", w.shell.banner.text())
        self.assertTrue(any(kind == "contact.enter" for _, kind, *_ in s.run.events))
        first = s.run.digest()
        w.shell.docks["metrics"].raise_()
        w.spin(0.1)
        self.assertGreater(w.shell.metrics.table.topLevelItemCount(), 5)
        self.assertIn("Contact force", [w.shell.metrics.table.topLevelItem(i).text(0) for i in range(5)])
        w.trigger("forces")
        self.assertTrue(w.shell.scenario.measures.isChecked())
        shown = w.shell.viewport.overlay.grab().toImage()
        self.shot("forces")
        w.trigger("forces")
        self.assertNotEqual(w.shell.viewport.overlay.grab().toImage(), shown, "forces are drawn over the scene")
        out = w.base / "run"  # the chosen kind of file adds its ending
        with mock.patch.object(QFileDialog, "getSaveFileName", return_value=(str(out), "Table (*.csv)")):
            w.trigger("export")
        w.until(lambda: out.with_suffix(".csv").exists())
        self.assertEqual(len(out.with_suffix(".csv").read_text().splitlines()), 242)
        self.assertEqual(w.shell.metrics.events.topLevelItemCount(), len(s.run.events))
        w.trigger("reset")
        self.assertEqual((s.run_tick, s.run.tick), (0, 0))
        s.run.advance(240)
        self.assertEqual(s.run.digest(), first)
        w.shell.scenario.seed.setValue(43)
        w.spin()
        self.assertIsNone(s.run)
        w.trigger("step")
        w.until(lambda: s.run_tick == 1)
        s.run.advance(239)
        self.assertNotEqual(s.run.digest(), first)
        w.shell.scenario.change(scenario="rig-motion")
        w.trigger("step")
        w.until(lambda: s.run_tick == 1)
        s.run.advance(100)
        s.scrub(100)
        self.assertEqual((s.info, s.handle, s.project.manifest), source)
        self.assertIn("Source unchanged", w.shell.facts.text())
        w.trigger("stop") if w.shell.actions_["stop"].isEnabled() else None
        self.assertIsNone(s.run)
        self.assertEqual(self.errors(), [])

    def test_slow_pictures_do_not_slow_the_physics(self):
        """A picture that takes 70 ms still shows a run at the speed of the clock."""
        w, s = self.w, self.w.session
        w.shell.set_workspace("simulation")
        w.view.hide()  # software drawing is slower than any graphics card
        s.posed.connect(lambda: time.sleep(0.07 if s.playing == "run" else 0))
        w.trigger("run")
        w.until(lambda: s.run_tick >= 20)
        began, tick = time.perf_counter(), s.run_tick
        w.until(lambda: s.run_tick >= tick + 120)
        speed = (s.run_tick - tick) * s.run.settings.dt / (time.perf_counter() - began)
        self.assertGreater(speed, 0.8)
        self.assertIn("Tick", w.shell.replay.hint.text())
        w.trigger("pause")
        self.assertEqual(s.run_tick, s.run.tick)
        self.assertEqual(self.errors(), [])


if __name__ == "__main__":
    unittest.main()
