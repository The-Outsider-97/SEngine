"""3D view of a task's native world: recordings, and rounds while they are played.

It draws the simulated colliders themselves at the poses that the physics engine computed.
"""

import json
import logging
import time
from dataclasses import replace
from types import SimpleNamespace
from uuid import UUID, uuid5

import moderngl
import numpy as np
from PySide6.QtCore import QEvent, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSlider, QVBoxLayout, QWidget

from ...domain.contracts.environment import task_key
from ...simulation.scene import matrix
from ...simulation.tasks import task_type
from ..panels.fields import button
from ..shell import theme
from .camera_controller import Camera
from .renderer import Renderer, Style
from .viewport_host import decode

log = logging.getLogger("sengine.viewport")
SPACE = UUID("8a4f9ab0-7a52-4f0e-9df0-0d6c1b6f2f11")
COLOURS = {  # linear base colour, metallic, roughness
    "floor": ((0.023, 0.026, 0.033), 0.0, 0.9), "plinth": ((0.07, 0.08, 0.09), 0.1, 0.6),
    "pedestal": ((0.05, 0.06, 0.07), 0.4, 0.45), "crate": ((0.36, 0.20, 0.09), 0.0, 0.8),
    "shoulder": ((0.90, 0.22, 0.03), 0.1, 0.4), "elbow": ((0.90, 0.22, 0.03), 0.1, 0.4),
    "wrist": ((0.10, 0.11, 0.12), 0.5, 0.35), "ball": ((0.90, 0.22, 0.03), 0.1, 0.4),
    "target": ((0.05, 0.50, 0.22), 0.0, 0.5), "zone ": ((0.10, 0.28, 0.75), 0.0, 0.6),
    "zone won": ((0.05, 0.50, 0.22), 0.0, 0.6), "zone lost": ((0.75, 0.08, 0.05), 0.0, 0.6),
}


PLAIN = ((0.25, 0.28, 0.31), 0.0, 0.6)  # colliders of a user-defined environment


def cuboid(size):
    corners = np.array([[(c >> i & 1) - 0.5 for i in range(3)] for c in range(8)]) * size
    quads = ((0, 4, 6, 2), (1, 3, 7, 5), (0, 1, 5, 4), (2, 6, 7, 3), (0, 2, 3, 1), (4, 5, 7, 6))
    faces = np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))], "u4")
    return corners, faces


def ball(diameter, rings=16, sectors=32):
    up, around = np.linspace(0, np.pi, rings + 1), np.linspace(0, 2 * np.pi, sectors, endpoint=False)
    grid = np.array([(np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)) for a in up for b in around])
    faces = []
    for i in range(rings):
        for j in range(sectors):
            a, b = i * sectors + j, i * sectors + (j + 1) % sectors
            c, d = a + sectors, b + sectors
            faces += [(a, c, d)] * (i < rings - 1) + [(a, d, b)] * (i > 0)
    return grid * diameter / 2, np.array(faces, "u4")


def faces_of(points):
    """Outward triangles around the convex hull of a few hundred points, added one at a time."""
    points = np.asarray(points, float)
    size = max(np.ptp(points, axis=0).max(), 1e-9)
    first = int(points[:, 0].argmin())
    second = int(np.linalg.norm(points - points[first], axis=1).argmax())
    along = (points[second] - points[first]) / np.linalg.norm(points[second] - points[first])
    off = points - points[first]
    third = int(np.linalg.norm(off - np.outer(off @ along, along), axis=1).argmax())
    flat = np.cross(points[second] - points[first], points[third] - points[first])
    flat /= np.linalg.norm(flat)
    fourth = int(np.abs(off @ flat).argmax())
    middle = points[[first, second, third, fourth]].mean(0)

    def outward(f):
        a, b, c = points[list(f)]
        n = np.cross(b - a, c - a)
        return f if n @ (a - middle) > 0 else (f[0], f[2], f[1])

    faces = [outward(f) for f in ((first, second, third), (first, second, fourth), (first, third, fourth),
                                  (second, third, fourth))]
    for i in range(len(points)):
        a, b, c = (points[[f[k] for f in faces]] for k in range(3))
        n = np.cross(b - a, c - a)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
        seen = np.einsum("ij,ij->i", n, points[i] - a) > 1e-7 * size
        if not seen.any():
            continue
        edges = {(f[k], f[(k + 1) % 3]) for f, s in zip(faces, seen) if s for k in range(3)}
        faces = [f for f, s in zip(faces, seen) if not s]
        faces += [(p, q, i) for p, q in edges if (q, p) not in edges]
    return np.array(faces, "u4")


def shape_mesh(solid):
    if solid.shape == "sphere":
        return ball(solid.size[0])
    if solid.shape == "convex":
        return np.array(solid.hull, float), faces_of(solid.hull)
    return cuboid(solid.size)


def scene_model(asset, tolerance, goal, zones=()):
    """The authored geometry itself, with the target and the event zones as more objects."""
    marker = model((), goal, tolerance, zones)
    return SimpleNamespace(
        index=SimpleNamespace(surfaces=[*asset.index.surfaces, *marker.index.surfaces]),
        buffers={**asset.buffers, **marker.buffers}, textures=asset.textures)


def model(solids, goal, tolerance, zones=()):
    """The solids as renderer input. A target line gets a flat strip as wide as the tolerance, a point a ball."""
    surfaces, buffers = [], {}

    def add(name, mesh, colour, alpha=1.0, glow=0.0):
        v, f = mesh
        n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        n = n / np.linalg.norm(n, axis=1, keepdims=True)
        rgb, metallic, roughness = colour
        material = dict(base_color=(*rgb, alpha), metallic=metallic, roughness=roughness,
                        emissive=[c * glow for c in rgb], alpha_mode="blend" if alpha < 1 else "opaque")
        oid = uuid5(SPACE, name)
        surfaces.append(SimpleNamespace(id=oid, material_json=json.dumps(material)))
        buffers[oid] = (v, f, n, np.zeros((0, 2)))

    for solid in solids:
        if solid.shape == "none":  # the frame of a joint
            surfaces.append(SimpleNamespace(id=uuid5(SPACE, solid.name), material_json="{}"))
            continue
        marker = solid.name == "target"
        add(solid.name, shape_mesh(solid), COLOURS.get(solid.name, PLAIN), 0.55 if marker else 1.0, 0.8 if marker else 0.0)
    if goal is not None:
        point = np.ndim(goal) == 1
        add("goal", ball(2 * tolerance) if point else cuboid((2 * tolerance, 1.2, 0.004)), COLOURS["target"],
            0.55 if point else 0.8, 0.8)
    for i, zone in enumerate(zones):
        add(f"zone {i}", cuboid(np.maximum(2 * np.array(zone.half), 0.01)), COLOURS[f"zone {zone.ends}"], 0.22, 0.5)
    return SimpleNamespace(index=SimpleNamespace(surfaces=surfaces), buffers=buffers, textures={})


class StageView(QOpenGLWidget):
    key = Signal(str, bool)  # name, down
    menu = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.camera = Camera()
        self.renderer = self.asset = self.loaded = self.error = None
        self.matrices = np.zeros((0, 4, 4))
        self.extra = self.mounts = None
        self.track = None  # which corners the camera stays with, for a creature that travels
        self.fit = None
        self.keys = frozenset()  # names that a running round listens to
        self.down = set()
        self.drag = None
        self.box = None
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(320, 200)
        self.setAccessibleName("Task view")
        self.setAccessibleDescription("Drag orbits. Middle drag pans. Wheel zooms. Home frames the task.")

    # ---- Content ----

    def set_model(self, solids, goal, tolerance, box, scene=None, mounts=None, zones=(), track=None):
        """Show other solids. `box` is what the camera should fit.

        With `scene` its own geometry is drawn, held by the solids as `mounts` says. With `track` the camera
        travels along, so that these corners and the target stay in view.
        """
        fresh = box != self.box
        self.asset = scene_model(scene, tolerance, goal, zones) if scene is not None \
            else model(solids, goal, tolerance, zones)
        self.mounts = mounts if scene is not None else None
        spots = ([goal if np.ndim(goal) == 1 else (goal, 0, 0.003)] if goal is not None else []) + [z.center for z in zones]
        self.extra = np.tile(np.eye(4), (len(spots), 1, 1))
        if spots:
            self.extra[:, :3, 3] = spots
        self.track, self.goal = track, goal if np.ndim(goal) == 1 else None
        if fresh:
            self.box, self.fit = box, None
            self.home()

    def set_pose(self, matrices):
        if self.mounts is not None:
            matrices = self.mounts.place(matrices)
        self.matrices = matrices if self.extra is None else np.concatenate((matrices, self.extra))
        self.go_along()
        self.update()

    def go_along(self):
        """Move the camera with a creature that travels. What the user did to the view stays."""
        if self.track is None or self.asset is None or len(self.matrices) != len(self.asset.index.surfaces):
            return  # the poses still belong to the task before this one
        aspect = self.width() / max(1, self.height())
        now = Camera().frame(*self.track(self.matrices, self.goal), aspect).zoom(0.86)
        if self.fit is None:
            self.camera = replace(self.camera, target=now.target, distance=now.distance)
        else:
            shift = np.subtract(now.target, self.fit.target)
            self.camera = replace(self.camera, target=tuple(map(float, np.add(self.camera.target, shift))),
                                  distance=self.camera.distance * now.distance / self.fit.distance)
        self.fit = now

    def clear(self):
        self.asset = self.box = None
        self.matrices = np.zeros((0, 4, 4))
        self.update()

    def home(self):
        if self.box:
            aspect = self.width() / max(1, self.height())
            self.camera = Camera(yaw=np.radians(-68), pitch=np.radians(14)).frame(*self.box, aspect).zoom(0.86)
            self.fit = None
            self.go_along()
        self.update()

    # ---- OpenGL ----

    def initializeGL(self):
        try:
            self.renderer = Renderer(moderngl.create_context(require=330), decode)
        except Exception as exc:
            self.error = "OpenGL 3.3 is not available on this display."
            log.error("renderer: %s", exc)
            return
        self.loaded = None
        self.context().aboutToBeDestroyed.connect(self.release)

    def release(self):
        if self.renderer is not None:
            self.makeCurrent()
            self.renderer.release()
            self.renderer = None
            self.doneCurrent()

    def paintGL(self):
        if self.renderer is None:
            return
        context = self.renderer.ctx
        target = context.detect_framebuffer(self.defaultFramebufferObject())
        ratio = self.devicePixelRatioF()
        size = max(1, round(self.width() * ratio)), max(1, round(self.height() * ratio))
        if self.asset is None:
            target.use()
            target.clear(*Style().background, 1)
            return
        if self.loaded is not self.asset:
            self.renderer.load(self.asset)
            self.loaded = self.asset
        if len(self.matrices) == len(self.asset.index.surfaces):
            self.renderer.render(target, size, self.camera, self.matrices, Style(grid=False), (0, 0, *size))
        context.enable_only(moderngl.NOTHING)

    # ---- Input ----

    def mousePressEvent(self, event):
        self.setFocus()
        self.drag = event.position()

    def mouseMoveEvent(self, event):
        if self.drag is None or not event.buttons():
            return
        at, height = event.position(), max(1, self.height())
        dx, dy = (at.x() - self.drag.x()) / height, (at.y() - self.drag.y()) / height
        self.drag = at
        pan = event.buttons() & Qt.MouseButton.MiddleButton or event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        self.camera = self.camera.pan(dx, dy) if pan else self.camera.orbit(dx * 4, dy * 4)
        self.update()

    def mouseReleaseEvent(self, _event):
        self.drag = None

    def wheelEvent(self, event):
        self.camera = self.camera.zoom(0.999 ** event.angleDelta().y())
        self.update()

    @staticmethod
    def name(event):
        plain = event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        return QKeySequence(event.key()).toString() if plain == Qt.KeyboardModifier.NoModifier else ""

    def event(self, event):
        # A key that the round uses must not trigger the window's shortcut of the same name.
        if event.type() == QEvent.Type.ShortcutOverride and self.name(event) in self.keys:
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event):
        name = self.name(event)
        if name in self.keys:
            if not event.isAutoRepeat() and name not in self.down:
                self.down.add(name)
                self.key.emit(name, True)
            return
        if event.key() == Qt.Key.Key_Home:
            self.home()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        name = QKeySequence(event.key()).toString()
        if name in self.down and not event.isAutoRepeat():
            self.down.discard(name)
            self.key.emit(name, False)
            return
        super().keyReleaseEvent(event)

    def focusOutEvent(self, event):
        for name in sorted(self.down):
            self.key.emit(name, False)
        self.down.clear()
        super().focusOutEvent(event)


BOXES = {"arm-reach": ((-0.55, -0.6, 0.0), (1.5, 0.6, 1.75)), "drop-target": ((-0.9, -0.7, 0.0), (0.9, 0.7, 2.15))}


class Mounts:
    """Where the objects of a document are, given the poses of the simulated solids.

    `rows` says which pose belongs to each part, because the native engine sorts its bodies in its own way.
    """

    def __init__(self, compiled, surfaces, rows):
        self.row = np.array(rows)
        mounts = [compiled.scene.mount(s.id) for s in surfaces]
        self.local = np.array([matrix(m.position, m.rotation) for m in mounts])
        self.part = np.array([-1 if m.part is None else m.part for m in mounts])

    def place(self, poses):
        out = self.local.copy()
        moved = self.part >= 0
        out[moved] = poses[self.row[self.part[moved]]] @ self.local[moved]
        return out


def corners_of(scene, surface):
    """The corners of an object in its own frame, or None when it draws nothing. `bounds` are in the frame of the scene."""
    v = np.asarray(scene.buffers[surface.id][0]) if surface.bounds is not None else ()
    return np.array(np.meshgrid(*zip(v.min(0), v.max(0)))).reshape(3, -1).T if len(v) else None


def frame_of(compiled, poses, scene, mounts, rows):
    """The box around what moves and where the target is. A large floor does not push the camera away."""
    points = []
    goal = compiled.definition.goal
    if goal.kind == "reach":
        points += [np.subtract(goal.center, goal.half), np.add(goal.center, goal.half)]
    for e in compiled.definition.events:
        if e.when.kind == "zone":
            points += [np.subtract(e.when.center, e.when.half), np.add(e.when.center, e.when.half)]
    parts = compiled.scene.parts
    if scene is not None:
        placed = mounts.place(poses)
        for i, s in enumerate(scene.index.surfaces):
            corners = corners_of(scene, s) if mounts.part[i] >= 0 else None
            if corners is not None:
                points += list(corners @ placed[i][:3, :3].T + placed[i][:3, 3])
    else:
        for part, pose in zip(parts, poses[rows]):
            if part.kind != "static":
                points += [pose[:3, 3] - max(part.half), pose[:3, 3] + max(part.half)]
    low, high = np.min(points, 0), np.max(points, 0)
    room = 0.25 * max(high - low)
    low, high = low - room, high + room
    return tuple(np.round(low, 2).tolist()), tuple(np.round(high, 2).tolist())


def travelling(compiled, scene, mounts, order):
    """For a creature that moves freely: the box around it and the target, from the poses on show. Otherwise None."""
    parts = compiled.scene.parts

    def root(i):
        while parts[i].parent is not None:
            i = parts[i].parent
        return i

    limbs = {i for i, p in enumerate(parts) if parts[root(i)].kind == "free"}
    if not any(parts[i].joint for i in limbs):
        return None
    if scene is None:
        rows = [(order[i], np.array(parts[i].hull) if parts[i].hull else np.outer((-1, 1), parts[i].half))
                for i in sorted(limbs) if parts[i].shape != "none"]
    else:
        rows = [(i, corners_of(scene, s)) for i, s in enumerate(scene.index.surfaces) if mounts.part[i] in limbs]
        rows = [(i, corners) for i, corners in rows if corners is not None]

    def box(matrices, goal):
        points = np.concatenate([corners @ matrices[i][:3, :3].T + matrices[i][:3, 3] for i, corners in rows])
        low, high = points.min(0), points.max(0)
        if goal is not None:
            low, high = np.minimum(low, goal), np.maximum(high, goal)
        room = 0.15 * max(high - low)
        return low - room, high + room

    return box


class Stage(QWidget):
    """The view with its caption and replay controls."""

    def __init__(self, studio):
        super().__init__()
        self.studio = studio
        self.recording = self.shown = None
        self.boxes = {}
        self.at = 0.0
        self.live = None  # the round on show
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        self.view = StageView()
        self.view.key.connect(self._key)
        box.addWidget(self.view, 1)
        strip = QWidget(objectName="strip")
        strip.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        strip.setFixedHeight(40)
        row = QHBoxLayout(strip)
        row.setContentsMargins(10, 0, 14, 0)
        row.setSpacing(8)
        self.play = button("play", tip="Replay (Space)", action=self.toggle)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setAccessibleName("Replay position")
        self.slider.sliderMoved.connect(self.seek)
        self.slider.actionTriggered.connect(lambda _: self.seek(self.slider.sliderPosition()))
        self.time = QLabel(objectName="note")
        self.time.setMinimumWidth(96)
        self.time.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        for w, stretch in ((self.play, 0), (self.slider, 1), (self.time, 0)):
            row.addWidget(w, stretch)
        self.strip = strip
        box.addWidget(strip)
        self.caption = QLabel(self.view, objectName="banner")
        self.caption.setTextFormat(Qt.TextFormat.PlainText)
        self.caption.move(8, 8)
        self.keys = QLabel(self.view, objectName="banner")
        self.keys.setTextFormat(Qt.TextFormat.RichText)
        self.clock = QTimer(self)
        self.clock.setTimerType(Qt.TimerType.PreciseTimer)
        self.clock.setInterval(8)
        self.clock.timeout.connect(self._tick)
        studio.staged.connect(self._staged)
        studio.played.connect(self._round)
        studio.changed.connect(self._emptied)
        studio.bench.seen.connect(self._seen)
        self.workspace = None
        self._show()

    def minimumSizeHint(self):
        return QSize(320, 240)

    # ---- Replay ----

    @property
    def playing(self):
        return self.clock.isActive()

    def set_workspace(self, name):
        """Rounds belong to the Game workspace. The others show recordings."""
        self.workspace = name
        self._round()
        self._staged(play=False)

    def _emptied(self):
        if self.studio.lab is None:
            self.clock.stop()
            self.recording = self.live = self.shown = None
            self.boxes = {}
            self.view.clear()
            self._show()

    def _load(self, solids, goal, parameters, poses):
        self.shown = solids, goal, parameters, poses
        if parameters.task != "authored":
            self.view.set_model(solids, goal, parameters.tolerance, BOXES[parameters.task])
            return
        compiled = task_type(parameters).plan.compiled
        scene = self.studio.bench.scenery(compiled)
        names = {s.name: row for row, s in enumerate(solids)}
        rows = [names[p.name] for p in compiled.scene.parts]
        mounts = Mounts(compiled, scene.index.surfaces, rows) if scene is not None else None
        # One box for one environment: the camera stays when only the target or the replay changes.
        if (compiled.key, scene is None) not in self.boxes:
            self.boxes = {(compiled.key, scene is None): frame_of(compiled, poses, scene, mounts, rows)}
        self.view.set_model(solids, goal, parameters.tolerance, self.boxes[compiled.key, scene is None], scene, mounts,
                            [SimpleNamespace(center=e.when.center, half=e.when.half, ends=e.ends)
                             for e in compiled.definition.events if e.when.kind == "zone"],
                            travelling(compiled, scene, mounts, rows))

    def _seen(self):
        """The authored geometry of what is on show may have arrived."""
        if self.shown is None or self.shown[2].task != "authored" or self.view.mounts is not None:
            return
        self._load(*self.shown)
        if self.live is None:
            self._show()

    def _staged(self, play=True):
        if self.live is not None:
            return
        self.recording = now = self.studio.recording
        if now is None:
            return
        self._load(now.solids, now.goal, now.parameters, now.frames[0])
        self.slider.setRange(0, len(now.frames) - 1)
        self.at = 0.0
        self.clock.stop()
        if play and len(now.frames) > 1 and self.isVisible():
            self.toggle()
        self._show()

    def toggle(self):
        now = self.recording
        if now is None or len(now.frames) < 2 or self.live is not None:
            return
        if self.playing:
            self.clock.stop()
        else:
            if self.at >= now.seconds:
                self.at = 0.0
            self.last = time.monotonic()
            self.clock.start()
        self._show()

    def _tick(self):
        now, at = self.recording, time.monotonic()
        self.at = min(now.seconds, self.at + at - self.last)
        self.last = at
        if self.at >= now.seconds or not self.isVisible():
            self.clock.stop()
        self._show()

    def seek(self, tick):
        if self.recording is not None and self.live is None:
            self.clock.stop()
            self.at = tick * self.recording.tick
            self._show()

    def step(self, ticks):
        if self.recording is not None and self.live is None:
            self.seek(max(0, min(len(self.recording.frames) - 1, self._index() + ticks)))

    def _index(self):
        return min(len(self.recording.frames) - 1, round(self.at / self.recording.tick))

    def _show(self):
        now = self.recording
        ready = now is not None and len(now.frames) > 1 and self.live is None
        self.play.setEnabled(ready)
        self.slider.setEnabled(ready)
        self.play.setIcon(theme.icon("pause" if self.playing else "play"))
        self.strip.setVisible(self.live is None)
        self.caption.setVisible(now is not None or self.live is not None)
        if self.live is None and now is not None:
            self.view.set_pose(now.frames[self._index()])
            self.slider.setValue(self._index())
            self.time.setText(f"{self.at:.2f} / {now.seconds:.2f} s")
            result = f" · {now.score.outcome.replace('-', ' ')}, reward {now.score.reward:.2f}" if now.score else ""
            self.caption.setText(now.title + result)
        elif now is None:
            self.time.setText("")
        self.caption.adjustSize()

    # ---- Live round ----

    def _round(self):
        now = self.studio.round if self.workspace == "game" else None
        if now is not self.live:
            self.live = now
            self.clock.stop()
            self.loaded = False
            if now is None:
                self.view.keys = frozenset()
                self._staged(play=False)
            else:
                now.framed.connect(self._frame)
        if now is not None:
            running = now.state in ("running", "paused") and now.driver == "player"
            self.view.keys = frozenset(b.key for b in self.studio.bindings(task_key(now.parameters)).keys) if running \
                else frozenset()
            names = {"starting": "Starting", "running": "Playing", "paused": "Paused", "failed": "Failed",
                     "thinking": "Simulation Agent is trying every action", "finished": "Round over"}
            text = names.get(now.state, "")
            if now.state in ("running", "paused") and now.view and now.parameters.task == "authored":
                events = task_type(now.parameters).plan.definition.events
                text += "".join(f" · {e.name}" for i, e in enumerate(events) if now.view.measures[f"event.{i + 1}"])
            if now.state == "finished":
                text = f"{now.view.outcome.replace('-', ' ').capitalize()} · reward {now.view.reward:.2f}"
            self.caption.setText(text)
            self.caption.adjustSize()
            self._place()
        self._show()
        self._hint()

    def _hint(self):
        now = self.live
        show = now is not None and now.driver == "player" and now.active
        if show:
            labels = {a.name: a.label for a in now.environment.actions}
            self.keys.setText(" &nbsp; ".join(f"<b>{b.key}</b> {labels[b.action]}" for b in
                                              self.studio.bindings(task_key(now.parameters)).keys))
        self.keys.setVisible(show)
        self._place()

    def _place(self):
        room = max(100, self.view.width() - 16)
        self.keys.setWordWrap(False)
        wide = self.keys.sizeHint().width()
        self.keys.setWordWrap(wide > room)
        self.keys.setFixedWidth(min(wide, room))
        self.keys.setFixedHeight(self.keys.heightForWidth(room) if wide > room else self.keys.sizeHint().height())
        self.keys.move(8, self.view.height() - self.keys.height() - 8)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        QTimer.singleShot(0, self._place)

    def _frame(self, matrices):
        now = self.live
        if now is None or self.sender() is not now:
            return
        if not self.loaded:
            self._load(now.solids, now.goal, now.parameters, matrices)
            self.loaded = True
        self.view.set_pose(matrices)

    def _key(self, name, down):
        if self.live is None:
            return
        action = next((b.action for b in self.studio.bindings(task_key(self.live.parameters)).keys if b.key == name), None)
        index = next((i for i, a in enumerate(self.live.environment.actions) if a.name == action), None)
        if index is not None:
            self.live.key(index, down)
