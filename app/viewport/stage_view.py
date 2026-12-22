"""3D view of a task's native world: recordings, and rounds while they are played.

It draws the simulated colliders themselves at the poses that the physics engine computed.
"""

import json
import logging
import time
from types import SimpleNamespace
from uuid import UUID, uuid5

import moderngl
import numpy as np
from PySide6.QtCore import QEvent, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSlider, QVBoxLayout, QWidget

from ..panels.fields import button
from ..shell import theme
from .camera_controller import Camera
from .renderer import Renderer, Style
from .viewport_host import decode

log = logging.getLogger("sengine.viewport")
SPACE = UUID("8a4f9ab0-7a52-4f0e-9df0-0d6c1b6f2f11")
COLOURS = {  # linear base colour, metallic, roughness
    "floor": ((0.022, 0.028, 0.034), 0.0, 0.9), "plinth": ((0.07, 0.08, 0.09), 0.1, 0.6),
    "pedestal": ((0.05, 0.06, 0.07), 0.4, 0.45), "crate": ((0.36, 0.20, 0.09), 0.0, 0.8),
    "shoulder": ((0.90, 0.22, 0.03), 0.1, 0.4), "elbow": ((0.90, 0.22, 0.03), 0.1, 0.4),
    "wrist": ((0.10, 0.11, 0.12), 0.5, 0.35), "ball": ((0.90, 0.22, 0.03), 0.1, 0.4),
    "target": ((0.02, 0.55, 0.45), 0.0, 0.5),
}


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


def model(solids, goal, tolerance):
    """The solids as renderer input. A target line gets a flat strip as wide as the tolerance."""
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
        mesh = ball(solid.size[0]) if solid.shape == "sphere" else cuboid(solid.size)
        marker = solid.name == "target"
        add(solid.name, mesh, COLOURS[solid.name], 0.55 if marker else 1.0, 0.8 if marker else 0.0)
    if goal is not None:
        add("goal", cuboid((2 * tolerance, 1.2, 0.004)), COLOURS["target"], 0.8, 0.8)
    return SimpleNamespace(index=SimpleNamespace(surfaces=surfaces), buffers=buffers, textures={})


class StageView(QOpenGLWidget):
    key = Signal(str, bool)  # name, down
    menu = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.camera = Camera()
        self.renderer = self.asset = self.loaded = self.error = None
        self.matrices = np.zeros((0, 4, 4))
        self.extra = None
        self.keys = frozenset()  # names that a running round listens to
        self.down = set()
        self.drag = None
        self.box = None
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(320, 200)
        self.setAccessibleName("Task view")
        self.setAccessibleDescription("Drag orbits. Middle drag pans. Wheel zooms. Home frames the task.")

    # ---- Content ----

    def set_model(self, solids, goal, tolerance, box):
        """Show other solids. `box` is what the camera should fit."""
        fresh = box != self.box
        self.asset = model(solids, goal, tolerance)
        self.extra = None
        if goal is not None:
            self.extra = np.eye(4)
            self.extra[:3, 3] = goal, 0, 0.003
        if fresh:
            self.box = box
            self.home()

    def set_pose(self, matrices):
        self.matrices = matrices if self.extra is None else np.concatenate((matrices, self.extra[None]))
        self.update()

    def clear(self):
        self.asset = self.box = None
        self.matrices = np.zeros((0, 4, 4))
        self.update()

    def home(self):
        if self.box:
            aspect = self.width() / max(1, self.height())
            self.camera = Camera(yaw=np.radians(-68), pitch=np.radians(14)).frame(*self.box, aspect).zoom(0.86)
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
        if len(self.matrices) == len(self.asset.buffers):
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


class Stage(QWidget):
    """The view with its caption and replay controls."""

    def __init__(self, studio):
        super().__init__()
        self.studio = studio
        self.recording = None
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
            self.recording = self.live = None
            self.view.clear()
            self._show()

    def _load(self, solids, goal, parameters):
        self.view.set_model(solids, goal, parameters.tolerance, BOXES[parameters.task])

    def _staged(self, play=True):
        if self.live is not None:
            return
        self.recording = now = self.studio.recording
        if now is None:
            return
        self._load(now.solids, now.goal, now.parameters)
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
            self.view.keys = frozenset(b.key for b in self.studio.bindings(now.parameters.task).keys) if running \
                else frozenset()
            names = {"starting": "Starting", "running": "Playing", "paused": "Paused", "failed": "Failed",
                     "thinking": "Simulation Agent is trying every action", "finished": "Round over"}
            text = names.get(now.state, "")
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
                                              self.studio.bindings(now.parameters.task).keys))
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
            self._load(now.solids, now.goal, now.parameters)
            self.loaded = True
        self.view.set_pose(matrices)

    def _key(self, name, down):
        if self.live is None:
            return
        action = next((b.action for b in self.studio.bindings(self.live.parameters.task).keys if b.key == name), None)
        index = next((i for i, a in enumerate(self.live.environment.actions) if a.name == action), None)
        if index is not None:
            self.live.key(index, down)
