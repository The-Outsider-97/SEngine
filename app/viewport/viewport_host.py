"""The one 3D view, shared by every workspace. Shows session state and reports gestures."""

import logging
import time
from dataclasses import replace

import moderngl
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF, QSurfaceFormat
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QWidget

from ...domain.contracts.asset import Transform
from ...geometry.placement import rigid_axes
from ...simulation.acting import creature
from ...simulation.solids import outline
from ...utils.engine_errors import EngineError
from ..shell import theme
from ..shell.session import flat, world_locals
from .camera_controller import Camera
from .gizmos import AXES, MOVE, ROTATE, SCALE, SELECT, Gizmo
from .renderer import LIT, Renderer, Style
from .selection import ground, resolve

log = logging.getLogger("sengine.viewport")
BOX = [(a, b) for a in range(8) for b in range(a) if bin(a ^ b).count("1") == 1]
MIME = "application/x-sengine-asset"
WATCHABLE = 0.15  # part of the view height that a model should fill before a run starts
ROOM = 1.8  # how much of its surroundings the camera shows when it goes to a model


def surface_format():
    """Set as the default before the application starts."""
    out = QSurfaceFormat()
    out.setVersion(3, 3)
    out.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    out.setDepthBufferSize(24)
    out.setSwapInterval(1)
    return out


def decode(data):
    image = QImage.fromData(data)
    if image.isNull():
        raise EngineError("asset")
    image = image.convertToFormat(QImage.Format.Format_RGBA8888).flipped()
    return image.width(), image.height(), bytes(image.constBits())


class Overlay(QWidget):
    """Handles, joints and labels, painted apart from the OpenGL state of the scene."""

    def __init__(self, viewport):
        super().__init__(viewport)
        self.viewport = viewport
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.viewport.draw_overlay(painter)
        painter.end()


class Viewport(QOpenGLWidget):
    ready = Signal()
    failed = Signal(str)
    menu = Signal(object)  # global position
    dropped = Signal(str, tuple)  # asset key, position in metres
    measured = Signal(tuple, tuple)
    tool_changed = Signal(str)
    view_changed = Signal()

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        self.camera = Camera()
        self.style_ = Style()
        self.tool = SELECT
        self.space = "local"
        self.colliders = True
        self.forces = False  # simulation: contacts, forces and joint measurements of the shown tick
        self.isolate = True  # rigging shows the rig without its surroundings
        self.bones = True
        self.reaching = False  # rigging: the move handle poses the joints above an object
        self.renderer = None
        self.info = {}
        self.error = None
        self.measuring = None  # None, or a list of picked points
        self.measurement = None  # (a, b, text)
        self.press = self.drag = self.hover = self.band = None
        self.loaded = None
        self.frame_ms = 0.0
        self.framed = set()
        self.overlay = Overlay(self)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.setMinimumSize(320, 200)
        self.setAccessibleName("3D viewport")
        self.setAccessibleDescription(
            "Left click selects. Right or Alt drag orbits. Middle or Shift right drag pans. Wheel zooms. F frames."
        )
        for signal in (session.posed, session.selected, session.changed, session.playback):
            signal.connect(self.refresh)
        self.follow = True  # simulation: stay with a model that travels
        self.guided = None  # (row of the model's body, where it was when the camera last looked)
        session.prepared.connect(self.approach)
        session.posed.connect(self.go_along)

    # ---- What a run is about ----

    def approach(self):
        """A run begins. Go to what moves, unless it can be seen well already, and stay with a model that travels."""
        run, session = self.session.run, self.session
        self.guided = None
        if run is None or self.renderer is None or self.loaded is None:
            return
        moving = {oid for oid, part in zip(run.order, run.carrier) if part >= 0}
        body = creature(session.info)
        ids = set(session.subtree([body.id])) if body is not None else moving
        matrices, hidden = session.frames()
        box = self.renderer.bounds(matrices, ids, hidden) if ids else None
        if box is None:
            return
        if not self.in_sight(*box):
            self.camera = self.camera.frame(*box, self.width() / max(1, self.height())).zoom(ROOM)
            self.view_changed.emit()
        if body is not None:
            row = run.order.index(body.id)
            self.guided = row, matrices[row][:3, 3].copy()
        self.refresh()

    def in_sight(self, low, high):
        """Whether a box is inside the view and large enough to watch."""
        corners = np.array([[(high if c >> i & 1 else low)[i] for i in range(3)] for c in range(8)])
        at, depth = self.camera.project(corners, self.width(), self.height())
        inside = (depth > 0).all() and (at >= 0).all() and (at <= (self.width(), self.height())).all()
        return bool(inside and np.ptp(at, axis=0).max() >= WATCHABLE * self.height())

    def go_along(self):
        """Move the camera as far as the model moved. What the operator did to the view stays."""
        if self.guided is None:
            return
        row, was = self.guided
        run = self.session.run
        matrices, _ = self.session.frames()
        if run is not None and self.session.workspace == "rigging" or row >= len(matrices):
            return
        now = matrices[row][:3, 3].copy()
        if self.follow:
            self.camera = replace(self.camera, target=tuple(map(float, np.add(self.camera.target, now - was))))
        self.guided = (row, now) if run is not None else None

    def refresh(self):
        """Redraw the scene and what lies over it."""
        self.update()
        self.overlay.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.overlay.setGeometry(self.rect())

    # ---- OpenGL ----

    def initializeGL(self):
        try:
            context = moderngl.create_context(require=330)
            self.renderer = Renderer(context, decode)
        except Exception as exc:  # reported in place of the scene
            self.error = "OpenGL 3.3 is not available on this display."
            log.error("renderer: %s", exc)
            self.failed.emit(self.error)
            return
        self.loaded = None
        self.info = {k: context.info[k] for k in ("GL_RENDERER", "GL_VERSION")}
        log.info("renderer %s, OpenGL %s", self.info["GL_RENDERER"], self.info["GL_VERSION"])
        self.context().aboutToBeDestroyed.connect(self.release)
        self.ready.emit()

    def release(self):
        if self.renderer is not None:
            self.makeCurrent()
            self.renderer.release()
            self.renderer = None
            self.doneCurrent()

    def pixels(self):
        ratio = self.devicePixelRatioF()
        return max(1, round(self.width() * ratio)), max(1, round(self.height() * ratio))

    def _sync(self):
        """Upload the shown document. Needs the current context."""
        asset = self.session.asset
        if asset is None:
            if self.loaded is not None:
                self.renderer.unload()
                self.loaded = None
        elif self.loaded is not asset:
            self.renderer.load(asset)
            first = asset.info.document not in self.framed
            self.loaded = asset
            if first:
                self.framed.add(asset.info.document)
                self.home()

    def style(self):
        """The frame style with the scene's own lights."""
        session = self.session
        lights, suns = [], []
        matrices, hidden = session.frames()
        order = {o.id: i for i, o in enumerate(session.info.objects)} if session.info else {}
        lit = [o for o in session.info.objects if o.component and o.component.light] if session.info else []
        if lit:
            worlds = session.worlds()[0]
            for obj in lit:
                if obj.id in session.hidden:
                    continue
                light, world = obj.component.light, worlds[order[obj.id]]
                colour = tuple(c * light.intensity for c in light.colour)
                back = world[:3, 2] / np.linalg.norm(world[:3, 2])
                if light.kind == "sun":
                    suns.append((tuple(map(float, back)), colour))
                else:
                    lights.append((tuple(map(float, world[:3, 3])), colour))
        base = self.style_
        level = 0.0
        if self.isolate:
            rig = self.rig_objects()
            if rig:
                hidden = hidden | {o.id for o in session.info.objects if o.id not in rig}
                box = self.renderer.bounds(matrices, rig, hidden) if self.renderer else None
                level = float(box[0][2]) if box else 0.0
        chosen = frozenset(session.subtree(session.selection)) if session.info else frozenset()
        sun = suns[0] if suns else (Style().sun if not lights else ((0, 0, 1), (0.0, 0.0, 0.0)))
        return matrices, Style(
            mode=base.mode, hidden=hidden, sun=sun, level=level,
            grid=base.grid or session.info is None or not session.info.objects, points=tuple(lights),
            selected=chosen if session.workspace != "rigging" else frozenset(),
            line_width=2.0 * self.devicePixelRatioF(), lines=self._lines(),
        )

    def rig_objects(self):
        """The rig and everything attached to it, in the rigging workspace."""
        session = self.session
        rig = session.info.rig if session.info else None
        if session.workspace != "rigging" or not rig or not rig.joints:
            return None
        joints = [j.object for j in rig.joints]
        roots = {session.object(o).parent or o for o in session.roots(joints)}
        line = {o for r in roots for o in session.line(r) if session.object(o).source} or roots
        return set(session.subtree([*line, *session.selection]))

    def _lines(self):
        """Collider edges in the scene, so solid objects cover them."""
        session = self.session
        if session.workspace != "simulation" or not self.colliders or session.asset is None:
            return ()
        out = []
        for shape, matrix, size, hull in self._solids():
            if shape == "box":
                corners = np.array([[(c >> i & 1) - 0.5 for i in range(3)] for c in range(8)]) * size
                corners = corners * 1.012 @ matrix[:3, :3].T + matrix[:3, 3]
                out.append(np.array([(corners[a], corners[b]) for a, b in BOX]))
            elif shape == "sphere":
                t = np.linspace(0, 2 * np.pi, 49)
                ring = np.stack((np.cos(t), np.sin(t), np.zeros(49)), 1) * size[0] / 2
                for turn in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
                    p = ring[:, turn] @ matrix[:3, :3].T + matrix[:3, 3]
                    out.append(np.stack((p[:-1], p[1:]), 1))
            elif hull is not None:
                p = hull @ matrix[:3, :3].T + matrix[:3, 3]
                lo, hi = p.min(0), p.max(0)
                corners = np.array([[(hi if c >> i & 1 else lo)[i] for i in range(3)] for c in range(8)])
                out.append(np.array([(corners[a], corners[b]) for a, b in BOX]))
        return ((np.concatenate(out), (0.80, 0.86, 0.90, 0.6)),) if out else ()

    def _solids(self):
        """Colliders of the selection, at their displayed pose."""
        session, chosen = self.session, set(self.session.selection)
        if not chosen:
            return
        chosen = set(session.subtree(chosen))
        if session.run is not None:
            for part, solid in zip(session.run.parts, session.run.colliders(session.run_tick)):
                if part.object in chosen:
                    yield solid
            return
        order = {o.id: i for i, o in enumerate(session.info.objects)}
        matrices, _ = session.frames()
        for obj in session.info.objects:
            if obj.id not in chosen or order[obj.id] >= len(matrices):
                continue
            try:
                solid = outline(session.asset, obj)
            except EngineError:
                continue  # the properties panel explains the problem
            if solid:
                shape, center, size, hull = solid
                matrix = matrices[order[obj.id]].copy()
                matrix[:3, 3] += matrix[:3, :3] @ center
                yield shape, matrix, size, hull

    def paintGL(self):
        if self.renderer is None:
            return
        began = time.perf_counter()
        context = self.renderer.ctx
        target = context.detect_framebuffer(self.defaultFramebufferObject())
        size = self.pixels()
        self._sync()
        matrices, style = self.style()
        self.renderer.render(target, size, self.camera, matrices, style, (0, 0, *size))
        context.enable_only(moderngl.NOTHING)
        self.frame_ms = (time.perf_counter() - began) * 1000

    # ---- Overlay ----

    def draw_overlay(self, p):
        w, h = self.width(), self.height()
        if self.error:
            p.fillRect(self.rect(), QColor(theme.WINDOW))
            p.setPen(QColor(theme.TEXT))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.error)
            return
        if self.session.workspace == "rigging" and self.bones:
            self._draw_bones(p, w, h)
        if self.session.workspace == "simulation" and self.forces and self.session.run is not None:
            self._draw_forces(p, w, h)
        for gizmo in self.gizmos():
            self._draw_gizmo(p, gizmo, w, h)
        if self.measuring is not None or self.measurement:
            self._draw_measure(p, w, h)
        if self.band:
            a, b = self.band
            p.setPen(QPen(QColor(theme.ACCENT), 1))
            p.setBrush(QColor(214, 179, 0, 36))
            p.drawRect(QRectF(a, b))
        self._draw_axes(p, w, h)
        if self.session.info is not None and not self.session.info.objects:
            p.setPen(QColor(theme.MUTED))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                       "Empty scene. Drag an asset here or use File > Import SGEO.")
        elif self.session.info is None:
            p.setPen(QColor(theme.MUTED))
            text = "Opening document…" if self.session.job else "No document is open. Double-click a file in the Asset Browser."
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, text)

    def _draw_axes(self, p, w, h):
        rig = self.session.workspace == "rigging"
        centre = np.array((44.0, h - 44.0) if rig else (w - 62.0, 66.0))
        right, up, back = self.camera.axes()
        rows = sorted(range(3), key=lambda i: back[i])
        font = QFont(self.font())
        font.setPixelSize(14)
        font.setBold(True)
        p.setFont(font)
        for i in rows:
            tip = np.array((right[i], -up[i]))
            end = centre + tip * 34
            colour = QColor(theme.AXIS[i])
            if np.linalg.norm(tip) > 0.12:
                arrow(p, centre, end, colour, 2.0, 8)
            label = centre + tip * 47 if np.linalg.norm(tip) > 0.12 else centre + (12, -10)
            p.setPen(QColor(theme.TEXT))
            p.drawText(QRectF(label[0] - 10, label[1] - 10, 20, 20), Qt.AlignmentFlag.AlignCenter, "XYZ"[i])
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.TEXT))
        p.drawEllipse(QPointF(*centre), 3, 3)

    def pivots(self):
        """Joint positions in the displayed pose, and links between them."""
        session = self.session
        rig = session.info.rig if session.info else None
        if rig is None:
            return {}, []
        worlds = session.worlds()[0]
        rows = {o.id: i for i, o in enumerate(session.info.objects)}
        parents = {o.id: o.parent for o in session.info.objects}
        spots = {j.object: worlds[rows[j.object]][:3, 3] for j in rig.joints if j.object in rows}
        links = []
        for oid in spots:
            above = parents[oid]
            while above is not None and above not in spots:
                above = parents[above]
            if above is not None:
                links.append((above, oid))
        base = {}
        for oid in spots:
            if not any(child == oid for _, child in links) and parents[oid] is not None:
                base[parents[oid]] = worlds[rows[parents[oid]]][:3, 3]
                links.append((parents[oid], oid))
        return {**base, **spots}, links

    def _draw_bones(self, p, w, h):
        spots, links = self.pivots()
        if not spots:
            return
        ids = list(spots)
        pixels, depth = self.camera.project(np.array([spots[i] for i in ids]), w, h)
        at = {i: (pixels[n], depth[n]) for n, i in enumerate(ids)}
        bone = QColor(theme.ACCENT_INK)
        p.setPen(round_pen(bone, 4))
        for a, b in links:
            if at[a][1] > 0 and at[b][1] > 0:
                p.drawLine(QPointF(*at[a][0]), QPointF(*at[b][0]))
        for oid, (spot, d) in at.items():
            if d <= 0:
                continue
            if oid in self.session.selection:
                p.setPen(QPen(QColor(theme.MARK), 2))
                p.setBrush(QColor(36, 58, 85, 235))
                p.drawEllipse(QPointF(*spot), 15, 15)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(theme.MARK))
                p.drawEllipse(QPointF(*spot), 5, 5)
            else:
                p.setPen(QPen(bone, 2))
                p.setBrush(QColor(70, 67, 41, 225))
                p.drawEllipse(QPointF(*spot), 9, 9)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(bone)
                p.drawEllipse(QPointF(*spot), 4, 4)

    def joint_at(self, x, y):
        """A drawn joint marker under the pointer."""
        if self.session.workspace != "rigging" or not self.bones or self.session.info is None:
            return None
        joints = {j.object for j in self.session.info.rig.joints} if self.session.info.rig else set()
        spots, _ = self.pivots()
        best, found = 14.0, None
        for oid, spot in spots.items():
            pixel, depth = self.camera.project(spot, self.width(), self.height())
            d = np.hypot(pixel[0][0] - x, pixel[0][1] - y)
            if oid in joints and depth[0] > 0 and d < best:
                best, found = d, oid
        return found

    def _draw_gizmo(self, p, gizmo, w, h):
        active = (self.drag["gizmo"].mode, self.drag["handle"]) if self.drag else self.hover
        for handle in gizmo.layout(self.camera, w, h):
            lit = (gizmo.mode, handle.name) == active
            colour = QColor(theme.ACCENT if lit else "#e8edf1")
            if handle.name in AXES and not lit:
                colour = QColor(theme.AXIS[AXES.index(handle.name)])
            if handle.kind == "axis":
                a, b = handle.points
                if gizmo.mode == MOVE:
                    arrow(p, a, b, colour, 3.0, 14)
                else:
                    p.setPen(QPen(colour, 3))
                    p.drawLine(QPointF(*a), QPointF(*b))
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(colour)
                    p.drawRect(QRectF(b[0] - 5, b[1] - 5, 10, 10))
            elif handle.kind == "ring":
                p.setPen(round_pen(colour, 4 if lit else 3))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPolyline(QPolygonF([QPointF(*q) for q in handle.points]))
            elif handle.kind == "plane":
                axis = {"yz": 0, "zx": 1, "xy": 2}[handle.name]
                fill = QColor(theme.ACCENT if lit else theme.AXIS[axis])
                fill.setAlpha(150)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(fill)
                p.drawPolygon(QPolygonF([QPointF(*q) for q in handle.points]))
            else:
                p.setPen(QPen(QColor(theme.WINDOW), 1))
                p.setBrush(colour)
                x, y = handle.points[0]
                p.drawRect(QRectF(x - 5, y - 5, 10, 10))
        if self.drag and self.drag.get("text"):
            x, y = self.drag["now"]
            label(p, x + 18, y + 18, self.drag["text"])

    def _draw_forces(self, p, w, h):
        """What the solver measured at the shown tick. Arrow length grows with the square root of the force."""
        session, run = self.session, self.session.run
        tick = min(session.run_tick, run.tick)
        frame = run.frames[tick]
        rows = [(point, force, theme.ACCENT) for point, force, _, _ in run.touching(tick) or ()]
        rows += [(frame[part][:3, 3], force, theme.MARK) for part, force in run.pushed(tick)]
        top = max([run.hardest, *(np.linalg.norm(f) for _, f, _ in rows)], default=0)
        values = []  # x, y and text, the strongest first
        if rows and top > 0:
            sizes = np.array([np.linalg.norm(f) for _, f, _ in rows])
            starts = np.array([a for a, _, _ in rows], float)
            reach = self.camera.distance * 0.12 * np.sqrt(sizes / top) / np.maximum(sizes, 1e-12)
            ends = starts + np.array([f for _, f, _ in rows]) * reach[:, None]
            a, front = self.camera.project(starts, w, h)
            b, far = self.camera.project(ends, w, h)
            for i in np.flatnonzero((front > 0) & (far > 0)):
                colour = QColor(rows[i][2])
                arrow(p, a[i], b[i], colour, 2.0, 8)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(colour)
                p.drawEllipse(QPointF(*a[i]), 3, 3)
            for i in np.argsort(-sizes)[:3]:  # the strongest ones with their value
                if sizes[i] > 0 and front[i] > 0 and far[i] > 0:
                    values.append((*(b[i] + (8, -8)), f"{sizes[i]:.3g} N"))
        rig = session.info.rig
        joints = [j for j in rig.joints if run.joint(tick, j.object)] if rig else []
        if len(joints) > 8:
            joints = [j for j in joints if j.object in session.selection]
        places = self.pivots()[0] if joints else {}
        for j in joints:
            value, _, effort = run.joint(tick, j.object)
            turns = j.kind != "prismatic"
            at, front = self.camera.project(places[j.object], w, h)
            if front[0] > 0:
                values.append((at[0][0] + 14, at[0][1], f"{np.degrees(value):.0f}°, {effort:.3g} N m" if turns
                               else f"{value * 1000:.0f} mm, {effort:.3g} N"))
        boxes = [badge(p, *v) for v in values]
        for (x, y, text), was, box in zip(values, boxes, apart(boxes)):
            if box != was:  # a line leads back to what the value belongs to
                p.setPen(QPen(QColor(theme.MUTED), 1))
                p.drawLine(QPointF(x, y), QPointF(x, box.center().y()))
            label(p, x, box.center().y(), text)

    def _draw_measure(self, p, w, h):
        points = list(self.measuring or ())
        text = None
        if self.measurement:
            *points, text = self.measurement
        if points:
            pixels, depth = self.camera.project(np.array(points), w, h)
            p.setPen(QPen(QColor(theme.ACCENT), 2))
            if len(points) == 2 and (depth > 0).all():
                p.drawLine(QPointF(*pixels[0]), QPointF(*pixels[1]))
                if text:
                    label(p, *(pixels.mean(0) + (10, -10)), text)
            p.setBrush(QColor(theme.ACCENT))
            for q in pixels[depth > 0]:
                p.drawEllipse(QPointF(*q), 4, 4)
        if self.measuring is not None:
            label(p, w / 2 - 130, h - 24,
                  "Click the first point. Esc cancels." if not points else "Click the second point. Esc cancels.")

    # ---- Tools ----

    def set_tool(self, tool):
        self.tool = tool
        self.tool_changed.emit(tool)
        self.refresh()

    def set_reaching(self, on):
        """Whether the move handle poses the joints above an object instead of moving the object itself."""
        self.reaching = bool(on)
        self.refresh()

    def set_space(self, space):
        self.space = space
        self.tool_changed.emit(self.tool)
        self.refresh()

    def set_style(self, **values):
        for name, value in values.items():
            setattr(self.style_, name, value)
        self.view_changed.emit()
        self.refresh()

    def set_ortho(self, on):
        self.camera = Camera(**{**self.camera.__dict__, "ortho": bool(on)})
        self.view_changed.emit()
        self.refresh()

    def gizmos(self):
        """Handles for the current selection. A selected joint can move and turn at once."""
        if self.drag:
            return [self.drag["gizmo"]]
        main = self.gizmo()
        if main is None:
            return []
        if self.tool == SELECT and self.session.workspace == "rigging" and main.mode != MOVE:
            world = self.session.world_of(self.session.selection[-1])
            axes = rigid_axes(world) if self.space == "local" else np.eye(3)
            return [Gizmo(MOVE, world[:3, 3].copy(), axes, reach=64), main]
        return [main]

    def handle_at(self, x, y):
        """(gizmo, handle) under the pointer, or None."""
        found = [(g, g.hit(self.camera, self.width(), self.height(), x, y)) for g in self.gizmos()]
        return next(((g, name) for g, name in found if name), None)

    def gizmo(self):
        """The handle set of the active tool, or None."""
        session = self.session
        if self.tool == SELECT and session.workspace != "rigging" or not session.selection:
            return None
        if session.info is None or session.playing or not session.editable:
            return None
        if session.workspace != "rigging" and not session.at_rest:
            return None
        oid = session.selection[-1]
        world = session.world_of(oid)
        if world is None:
            return None
        axes = rigid_axes(world) if self.space == "local" or self.tool == SCALE else np.eye(3)
        origin = world[:3, 3].copy()
        mode, names = self.tool, AXES
        joint = self._joint(oid)
        if session.workspace == "rigging" and self.reaching and mode == SELECT and session.chain(oid):
            return Gizmo(MOVE, origin, axes)
        if session.workspace == "rigging" and mode in (SELECT, ROTATE) and joint is not None:
            # A joint turns only around its own axis.
            if joint.kind != "revolute":
                if mode == SELECT:
                    return None
            else:
                axes = joint_axes(world, joint)
                names = ("z",)
            mode = ROTATE
        elif mode == SELECT:
            return None
        return Gizmo(mode, origin, axes, names)

    def _joint(self, oid):
        rig = self.session.info.rig if self.session.info else None
        return next((j for j in rig.joints if j.object == oid), None) if rig else None

    def begin_measure(self):
        self.measuring, self.measurement = [], None
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setFocus()
        self.refresh()

    def end_measure(self):
        self.measuring = None
        self.unsetCursor()
        self.refresh()

    def show_measurement(self, a, b, text):
        self.measurement = (a, b, text)
        self.refresh()

    # ---- Camera ----

    def home(self):
        """The scene camera when there is one, else everything in view."""
        session = self.session
        found = [o for o in session.info.objects if o.component and o.component.camera]
        if found and session.workspace != "rigging":
            self.look_through(found[0].id)
        else:
            self.frame(())

    def look_through(self, oid):
        obj, world = self.session.object(oid), self.session.world_of(oid)
        matrices, hidden = self.session.frames()
        target = None
        if self.renderer and self.loaded:
            target = self.renderer.bounds(matrices, None, hidden)
        distance = 4.2 if target is None else float(np.clip(np.linalg.norm(target[1] - target[0]) / 2, 0.5, 4.2))
        self.camera = Camera.from_matrix(world, obj.component.camera.fov, distance)
        self.view_changed.emit()
        self.refresh()

    def frame(self, ids=None):
        """Fit the selection, or everything for an empty tuple."""
        if self.renderer is None or self.loaded is None:
            return
        session = self.session
        ids = session.selection if ids is None else ids
        chosen = set(session.subtree(ids)) if ids else None
        if chosen is None:
            chosen = self.rig_objects()
        matrices, hidden = session.frames()
        box = self.renderer.bounds(matrices, chosen, hidden)
        if box is None and ids:
            world = session.world_of(ids[-1])
            if world is not None:
                box = world[:3, 3] - 0.3, world[:3, 3] + 0.3
        if box:
            self.camera = self.camera.frame(*box, self.width() / max(1, self.height())).zoom(0.85)
            self.view_changed.emit()
            self.refresh()

    def look(self, yaw, pitch):
        self.camera = Camera(**{**self.camera.__dict__, "yaw": np.radians(yaw), "pitch": np.radians(pitch)})
        self.view_changed.emit()
        self.refresh()

    # ---- Picking ----

    def pick(self, x, y):
        """The object under a widget position."""
        if self.renderer is None or self.loaded is None:
            return None
        ratio = self.devicePixelRatioF()
        self.makeCurrent()
        matrices, style = self.style()
        found = self.renderer.pick(self.camera, self.pixels(), matrices, style, x * ratio, y * ratio)
        self.doneCurrent()
        return found

    def surface(self, x, y):
        """The nearest mesh point under a widget position, in metres."""
        oid = self.pick(x, y)
        origin, direction = self.camera.ray(x, y, self.width(), self.height())
        if oid is None:
            return ground(origin, direction)
        asset = self.loaded
        row = next(i for i, s in enumerate(asset.index.surfaces) if s.id == oid)
        matrix = self.session.frames()[0][row]
        v, f, *_ = asset.buffers[oid]
        inverse = np.linalg.inv(matrix)
        o, d = inverse[:3, :3] @ origin + inverse[:3, 3], inverse[:3, :3] @ direction
        a, b, c = np.asarray(v)[np.asarray(f)].transpose(1, 0, 2)
        e1, e2 = b - a, c - a
        q = np.cross(d, e2)
        det = (e1 * q).sum(1)
        det = np.where(np.abs(det) < 1e-15, np.nan, det)
        s = o - a
        u = (s * q).sum(1) / det
        r = np.cross(s, e1)
        t = (e2 * r).sum(1) / det
        with np.errstate(invalid="ignore"):
            good = (u >= -1e-6) & ((r @ d) / det >= -1e-6) & (u + (r @ d) / det <= 1 + 1e-6)
        t = np.where(good, t, np.inf)
        if self.camera.ortho:
            best = t[np.isfinite(t)].min() if np.isfinite(t).any() else None
        else:
            t = np.where(t > 0, t, np.inf)
            best = t.min() if np.isfinite(t).any() else None
        return tuple(map(float, origin + direction * best)) if best is not None else None

    # ---- Pointer ----

    def mousePressEvent(self, event):
        self.setFocus()
        x, y = event.position().x(), event.position().y()
        button, mods = event.button(), event.modifiers()
        self.press = dict(button=button, at=(x, y), last=(x, y), moved=False, mods=mods)
        if button != Qt.MouseButton.LeftButton or mods & Qt.KeyboardModifier.AltModifier or self.measuring is not None:
            return
        found = self.handle_at(x, y)
        if found:
            self._begin(*found, (x, y))

    def _begin(self, gizmo, handle, at):
        session = self.session
        roots = session.roots(session.selection)
        joint = self._joint(session.selection[-1])
        turning = session.workspace == "rigging" and gizmo.mode == ROTATE and joint is not None and joint.kind == "revolute"
        self.drag = dict(gizmo=gizmo, handle=handle, start=at, now=at, text="", moved=False)
        chain = session.chain(session.selection[-1]) if self.reaching and session.workspace == "rigging" \
            and gizmo.mode == MOVE else ()
        if chain:
            self.drag.update(chain=session.selection[-1], point=gizmo.origin.copy(), result=None)
        elif turning:
            value = session.worlds()[2][joint.object]
            self.drag.update(joint=joint, value=value, result=value)
        else:
            worlds = session.worlds()[0].copy()
            rows = {o.id: i for i, o in enumerate(session.info.objects)}
            self.drag.update(worlds=worlds, targets={oid: worlds[rows[oid]].copy() for oid in roots}, result=None)

    def _move(self, x, y, mods):
        drag, session = self.drag, self.session
        gizmo = drag["gizmo"]
        snap = None
        if mods & Qt.KeyboardModifier.ControlModifier:
            snap = {MOVE: 0.05, ROTATE: np.radians(5), SCALE: 0.1}[gizmo.mode]
        delta = gizmo.drag(drag["handle"], self.camera, self.width(), self.height(), drag["start"], (x, y), snap)
        drag["now"], drag["moved"] = (x, y), True
        if "joint" in drag:
            axis = gizmo.axes[2]
            angle = float(np.arctan2(axis @ np.array((delta[2, 1] - delta[1, 2], delta[0, 2] - delta[2, 0],
                                                       delta[1, 0] - delta[0, 1])) / 2, (np.trace(delta[:3, :3]) - 1) / 2))
            joint = drag["joint"]
            drag["result"] = float(np.clip(drag["value"] + angle, joint.lower, joint.upper))
            drag["text"] = f"{np.degrees(drag['result']):.1f}°"
            session.preview(joints={joint.object: drag["result"]})
            return
        if "chain" in drag:
            point = drag["point"] + delta[:3, 3]
            session.joints = {}
            drag["result"], miss = session.reach(drag["chain"], point)
            drag["text"] = "Reached" if miss < 0.001 else f"{miss * 1000:.0f} mm short"
            session.preview(joints=drag["result"])
            return
        targets = {oid: delta @ world for oid, world in drag["targets"].items()}
        drag["result"] = world_locals(session.info, drag["worlds"], targets)
        if gizmo.mode == MOVE:
            drag["text"] = "  ".join(f"{v:+.3f}" for v in delta[:3, 3]) + " m"
        elif gizmo.mode == ROTATE:
            turned = np.degrees(np.arccos(np.clip((np.trace(delta[:3, :3]) - 1) / 2, -1, 1)))
            drag["text"] = f"{turned:.1f}°"
        else:
            drag["text"] = "× " + "  ".join(f"{v:.2f}" for v in np.diag(gizmo.axes @ delta[:3, :3] @ gizmo.axes.T))
        session.preview(drag["result"])

    def cancel_drag(self):
        """Drop the gesture and leave the document as it was."""
        if self.drag:
            self.drag = None
            self.press = None
            self.session.preview()
            return True
        return False

    def mouseMoveEvent(self, event):
        x, y = event.position().x(), event.position().y()
        press = self.press
        if press is None:
            found = self.handle_at(x, y)
            hover = (found[0].mode, found[1]) if found else None
            if hover != self.hover:
                self.hover = hover
                self.refresh()
            return
        if not press["moved"] and np.hypot(x - press["at"][0], y - press["at"][1]) < 3:
            return
        press["moved"] = True
        dx, dy = x - press["last"][0], y - press["last"][1]
        press["last"] = (x, y)
        if self.drag:
            self._move(x, y, event.modifiers())
            return
        middle = press["button"] == Qt.MouseButton.MiddleButton
        shift = bool(press["mods"] & Qt.KeyboardModifier.ShiftModifier)
        left = press["button"] == Qt.MouseButton.LeftButton
        alt = bool(press["mods"] & Qt.KeyboardModifier.AltModifier)
        if middle or shift and not left:
            self.camera = self.camera.pan(dx / self.height(), dy / self.height())
        elif not left or alt:
            self.camera = self.camera.orbit(dx * 0.006, dy * 0.006)
        elif self.measuring is None:
            self.band = (QPointF(*press["at"]), QPointF(x, y))
        self.view_changed.emit()
        self.refresh()

    def mouseReleaseEvent(self, event):
        press, self.press = self.press, None
        if press is None:
            return
        x, y = event.position().x(), event.position().y()
        if self.drag:
            drag, self.drag = self.drag, None
            if drag["moved"]:
                self._commit(drag)
            else:
                self.session.preview()
            return
        if self.band:
            (a, b), self.band = self.band, None
            self._select_box(a, b, press["mods"])
            return
        if press["moved"]:
            return
        if press["button"] == Qt.MouseButton.RightButton:
            self._click(x, y, press["mods"], keep=True)
            self.menu.emit(event.globalPosition().toPoint())
        elif press["button"] == Qt.MouseButton.LeftButton:
            if self.measuring is not None:
                self._measure(x, y)
            else:
                self._click(x, y, press["mods"])

    def _click(self, x, y, mods, keep=False):
        session = self.session
        if session.info is None:
            return
        found = self.joint_at(x, y)
        if found is None:
            exact = bool(mods & Qt.KeyboardModifier.AltModifier)
            picked = self.pick(x, y)
            if keep and picked is not None and picked in session.subtree(session.selection):
                return
            found = resolve(session.info, picked, session.selection, session.workspace, exact)
        extend = bool(mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier))
        if found is None:
            if not extend:
                session.select(())
        else:
            session.select((found,), extend=extend)

    def _select_box(self, a, b, mods):
        if self.renderer is None or self.loaded is None:
            return
        ratio = self.devicePixelRatioF()
        self.makeCurrent()
        matrices, style = self.style()
        found = self.renderer.pick_box(self.camera, self.pixels(), matrices, style,
                                       a.x() * ratio, a.y() * ratio, b.x() * ratio, b.y() * ratio)
        self.doneCurrent()
        info = self.session.info
        chosen = dict.fromkeys(resolve(info, oid, (), self.session.workspace) for oid in found)
        extend = bool(mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier))
        kept = self.session.selection if extend else ()
        self.session.select((*kept, *chosen))
        self.refresh()

    def _measure(self, x, y):
        point = self.surface(x, y)
        if point is None:
            return
        self.measuring.append(point)
        if len(self.measuring) == 2:
            a, b = self.measuring
            self.end_measure()
            self.show_measurement(a, b, "Measuring…")
            self.measured.emit(a, b)
        self.refresh()

    def _commit(self, drag):
        """One gesture becomes one revision."""
        session = self.session
        if "joint" in drag:
            session.set_joint(drag["joint"].object, drag["result"])
            return
        if "chain" in drag:
            if not drag["result"] or not session.set_joints("Reach", drag["result"]):
                session.preview()
            return
        changes = [Transform(op="transform", id=oid, value=flat(m)) for oid, m in (drag["result"] or {}).items()]
        word = {MOVE: "Move", ROTATE: "Rotate", SCALE: "Scale"}[drag["gizmo"].mode]
        if not changes or not session.edit(word, changes):
            session.preview()

    def wheelEvent(self, event):
        self.camera = self.camera.zoom(0.9 ** (event.angleDelta().y() / 120))
        self.view_changed.emit()
        self.refresh()
        event.accept()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.measuring is None:
            self.press = None
            if self.session.selection:
                self.frame()

    def leaveEvent(self, _event):
        if self.hover:
            self.hover = None
            self.refresh()

    def keyPressEvent(self, event):
        key = event.key()
        if key == Qt.Key.Key_Escape:
            if self.measuring is not None:
                self.end_measure()
            elif self.measurement:
                self.measurement = None
                self.refresh()
            elif not self.cancel_drag():
                self.session.select(())
            return
        steps = {Qt.Key.Key_Left: (-0.1, 0), Qt.Key.Key_Right: (0.1, 0), Qt.Key.Key_Up: (0, 0.1), Qt.Key.Key_Down: (0, -0.1)}
        if key in steps:
            dx, dy = steps[key]
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                self.camera = self.camera.pan(-dx / 2, dy / 2)
            else:
                self.camera = self.camera.orbit(-dx, dy)
        elif key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.camera = self.camera.zoom(0.9)
        elif key == Qt.Key.Key_Minus:
            self.camera = self.camera.zoom(1 / 0.9)
        else:
            super().keyPressEvent(event)
            return
        self.view_changed.emit()
        self.refresh()

    # ---- Drag and drop ----

    def dragEnterEvent(self, event):
        data = event.mimeData()
        files = [u.toLocalFile() for u in data.urls()] if data.hasUrls() else []
        if self.session.editable and (data.hasFormat(MIME) or any(f.lower().endswith(".sgeo") for f in files)):
            event.acceptProposedAction()

    def dragMoveEvent(self, event):
        event.acceptProposedAction()

    def dropEvent(self, event):
        data = event.mimeData()
        x, y = event.position().x(), event.position().y()
        origin, direction = self.camera.ray(x, y, self.width(), self.height())
        spot = ground(origin, direction)
        if spot is None or np.linalg.norm(np.array(spot) - self.camera.target) > 50:
            spot = (self.camera.target[0], self.camera.target[1], 0.0)
        names = [bytes(data.data(MIME)).decode()] if data.hasFormat(MIME) else [
            u.toLocalFile() for u in data.urls() if u.toLocalFile().lower().endswith(".sgeo")]
        for name in names:
            self.dropped.emit(name, tuple(map(float, spot)))
        event.acceptProposedAction()

    # ---- Captures ----

    def thumbnail(self, asset, size=(368, 208)):
        """Render another document off screen and return a QImage."""
        if self.renderer is None:
            return None
        self.makeCurrent()
        try:
            worker = Renderer(self.renderer.ctx, decode)
            try:
                worker.load(asset)
                frames = np.array([s.frame for s in asset.index.surfaces]).reshape(-1, 4, 4)
                box = worker.bounds(frames)
                if box is None:
                    return None
                flat_ = box[1][2] - box[0][2] < 0.05
                camera = Camera(yaw=np.radians(-62), pitch=np.radians(38 if flat_ else 24), fov=np.radians(30))
                hidden = set()
                if len(asset.info.objects) > 30:  # a room is seen from above its near corner
                    camera = Camera(yaw=np.radians(-52), pitch=np.radians(34), fov=np.radians(34))
                camera = camera.frame(*box, size[0] / size[1])
                image = worker.image(size, camera.zoom(0.82), frames,
                                     Style(grid=False, transparent=True, hidden=frozenset(hidden)))
            finally:
                worker.release()
        finally:
            self.doneCurrent()
        return QImage(image.tobytes(), *size, QImage.Format.Format_RGBA8888).copy()


def joint_axes(world, joint):
    """Unit rows with the joint axis last, so the blue ring is the one that turns."""
    axis = world[:3, :3] @ np.array(joint.axis)
    axis = axis / np.linalg.norm(axis)
    side = np.cross(axis, (0, 0, 1) if abs(axis[2]) < 0.9 else (1, 0, 0))
    side = side / np.linalg.norm(side)
    return np.array((side, np.cross(axis, side), axis))


def round_pen(colour, width):
    out = QPen(colour, width)
    out.setCapStyle(Qt.PenCapStyle.RoundCap)
    return out


def arrow(p, a, b, colour, width, head):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    length = np.linalg.norm(d)
    if length < 1:
        return
    d = d / length
    n = np.array((-d[1], d[0]))
    base = b - d * head
    p.setPen(QPen(colour, width))
    p.drawLine(QPointF(*a), QPointF(*base))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(colour)
    p.drawPolygon(QPolygonF([QPointF(*b), QPointF(*(base + n * head * 0.42)), QPointF(*(base - n * head * 0.42))]))


def badge(p, x, y, text):
    """The place of a label."""
    return QRectF(x, y - 11, p.fontMetrics().horizontalAdvance(text) + 16, 22)


def apart(boxes, gap=3):
    """The same boxes, moved up or down as little as needed so that none covers another. Earlier ones stay."""
    placed = []
    for box in boxes:
        ways = [0.0] + [v for b in placed for v in (b.top() - gap - box.bottom(), b.bottom() + gap - box.top())]
        for way in sorted(ways, key=abs):
            moved = box.translated(0, way)
            if not any(moved.intersects(b) for b in placed):
                break
        placed.append(moved)
    return placed


def label(p, x, y, text):
    box = badge(p, x, y, text)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(*theme.SCRIM, 225))
    p.drawRoundedRect(box, 3, 3)
    p.setPen(QColor("#ffffff"))
    p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)


__all__ = ["LIT", "MIME", "Viewport", "surface_format"]
