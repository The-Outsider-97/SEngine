"""Clip timeline with editable keys, and the replay timeline of a physics run."""

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMenu, QScrollArea, QVBoxLayout, QWidget

from ...domain.contracts.asset import Animate
from ...rigging import rig_editor
from ...utils.engine_errors import EngineError
from ..shell import theme
from ..shell.session import edit_rig
from .fields import Number, button

RULER, ROW, NAMES, PAD = 52, 34, 296, 46
PROPERTY = {
    "joint": "Joint", "translation": "Position", "rotation_angle": "Rotation", "rotation_quaternion": "Rotation",
    "scale": "Scale", "visibility": "Visibility",
}


def spacing(span, width, target=95):
    """A round tick distance and its number of subdivisions."""
    raw = max(span, 1e-6) * target / max(width, 1)
    base = 10 ** np.floor(np.log10(raw))
    for step, parts in ((1, 5), (2, 4), (5, 5), (10, 5)):
        if base * step >= raw:
            return base * step, parts
    return base * 10, 5


def ruler(p, span, x0, x1, y, above=True):
    """Draw labelled ticks from 0 to span seconds between x0 and x1."""
    step, parts = spacing(span, x1 - x0)
    p.setPen(QPen(QColor(theme.MUTED), 1))
    p.drawLine(QPointF(x0, y), QPointF(x1, y))
    count = int(np.floor(span / step * parts + 1e-6))
    digits = 1 if step >= 0.1 else 3
    for i in range(count + 1):
        x = x0 + (x1 - x0) * i * step / parts / span
        major = i % parts == 0
        reach = 14 if major else 7
        p.setPen(QPen(QColor(theme.MUTED if major else theme.DIM), 1))
        p.drawLine(QPointF(x, y), QPointF(x, y - reach if above else y + reach))
        if major:
            p.setPen(QColor(theme.TEXT))
            box = QRectF(x - 40, y - 40 if above else y + 18, 80, 20)
            p.drawText(box, Qt.AlignmentFlag.AlignCenter, f"{i * step / parts:.{digits}f} s")


class Tracks(QWidget):
    """Painted rows of keys. Dragging previews, releasing commits once."""

    def __init__(self, panel):
        super().__init__()
        self.panel, self.session = panel, panel.session
        self.open = set()
        self.chosen = set()  # (track, key)
        self.drag = None
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Animation keys")
        self.setAccessibleDescription(
            "Left and Right move the time. K adds a key. Delete removes the selected keys."
        )

    # ---- Layout ----

    def rows(self):
        """(label, track indices, object, is detail)"""
        clip, info = self.session.clip, self.session.info
        if clip is None or info is None:
            return []
        groups = {}
        for i, track in enumerate(clip.tracks):
            groups.setdefault(track.object, []).append(i)
        order = {o.id: i for i, o in enumerate(info.objects)}
        out = []
        for oid in sorted(groups, key=lambda o: order.get(o, 0)):
            obj = self.session.object(oid)
            out.append((obj.name if obj else "Missing object", groups[oid], oid, False))
            if oid in self.open:
                for i in groups[oid]:
                    t = clip.tracks[i]
                    out.append((f"{PROPERTY[t.property]} · {t.interpolation}", [i], oid, True))
        return out

    def names(self):
        return min(NAMES, max(250, self.width() // 4))

    def span(self):
        return self.session.clip.duration if self.session.clip else 1.0

    def x_of(self, seconds):
        left = self.names() + PAD
        return left + (self.width() - 30 - left) * seconds / self.span()

    def time_of(self, x):
        left = self.names() + PAD
        return float(np.clip((x - left) / max(1, self.width() - 30 - left), 0, 1)) * self.span()

    def sizeHint(self):
        return QSize(500, RULER + ROW * max(1, len(self.rows())) + 6)

    def minimumSizeHint(self):
        return QSize(320, RULER + ROW * max(1, len(self.rows())) + 6)

    def shift(self):
        """Live offset of the dragged keys in seconds."""
        return self.drag["shift"] if self.drag and self.drag["kind"] == "keys" else 0.0

    def spots(self):
        """(x, y, track, key) for every drawn key."""
        clip = self.session.clip
        for r, (_, tracks, _, _) in enumerate(self.rows()):
            y = RULER + ROW * r + ROW / 2
            for t in tracks:
                for k, key in enumerate(clip.tracks[t].keys):
                    at = rig_editor.to_clip(clip.tracks[t], key.time)
                    if (t, k) in self.chosen:
                        at += self.shift()
                    yield self.x_of(at), y, t, k

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, names, session = self.width(), self.names(), self.session
        p.fillRect(self.rect(), QColor(theme.PANEL))
        clip = session.clip
        if clip is None:
            p.setPen(QColor(theme.MUTED))
            text = "No animation clip. Use Animation clip > New clip in Properties." if session.info else ""
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, text)
            return
        rows = self.rows()
        for r, (text, _tracks, oid, detail) in enumerate(rows):
            y = RULER + ROW * r
            chosen = oid in session.selection
            if chosen:
                p.fillRect(QRectF(0, y, names, ROW), QColor(theme.HEADER))
                p.fillRect(QRectF(names, y, w - names, ROW), QColor(theme.SELECT))
            p.setPen(QPen(QColor(theme.LINE), 1))
            p.drawLine(QPointF(0, y + ROW), QPointF(w, y + ROW))
            p.setPen(QPen(QColor(theme.BORDER), 1))
            p.drawLine(QPointF(self.x_of(0), y + ROW / 2), QPointF(self.x_of(self.span()), y + ROW / 2))
            if not detail:
                name = "down" if oid in self.open else "right"
                p.drawPixmap(QPointF(18, y + ROW / 2 - 7), theme.pixmap(name, theme.TEXT, 14))
            p.setPen(QColor(theme.MUTED if detail else theme.TEXT))
            p.drawText(QRectF(68 if detail else 52, y, names - 60, ROW), Qt.AlignmentFlag.AlignVCenter, text)
        if not rows:
            p.setPen(QColor(theme.MUTED))
            p.drawText(QRectF(0, RULER, w, ROW), Qt.AlignmentFlag.AlignCenter,
                       "No keys yet. Select a joint and press K to add one.")
        p.setPen(QPen(QColor(theme.LINE), 1))
        p.drawLine(QPointF(names, 0), QPointF(names, self.height()))
        ruler(p, self.span(), self.x_of(0), self.x_of(self.span()), RULER - 6)
        x = self.x_of(session.time)
        p.setPen(QPen(QColor(theme.ACCENT), 2))
        p.drawLine(QPointF(x, RULER - 14), QPointF(x, self.height()))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.ACCENT))
        p.drawRect(QRectF(x - 6, RULER - 20, 12, 12))
        for x, y, t, k in self.spots():
            on = (t, k) in self.chosen
            p.setPen(QPen(QColor(theme.WINDOW), 1))
            p.setBrush(QColor(theme.ACCENT if on else theme.TEXT))
            s = 7 if on else 6
            p.drawPolygon(QPolygonF([QPointF(x, y - s), QPointF(x + s, y), QPointF(x, y + s), QPointF(x - s, y)]))

    # ---- Editing ----

    def hit(self, x, y):
        near = [(abs(kx - x), t, k) for kx, ky, t, k in self.spots() if abs(kx - x) < 8 and abs(ky - y) < 11]
        if not near:
            return set()
        best = min(near)[0]
        return {(t, k) for d, t, k in near if d <= best + 0.5}

    def commit(self, label, clip):
        info = self.session.info
        return self.session.edit(label, [Animate(op="animate", value=rig_editor.set_clip(edit_rig(info), clip))])

    def _try(self, label, work):
        """Run a pure edit and commit it, or explain why it is not possible."""
        try:
            clip = work()
        except EngineError as exc:
            self.session.noticed.emit("warning", f"{label}: {exc}")
            self.update()
            return False
        return self.commit(label, clip)

    def mousePressEvent(self, event):
        self.setFocus()
        if self.session.clip is None:
            return
        x, y = event.position().x(), event.position().y()
        if y < RULER and x > self.names():
            self.drag = dict(kind="time")
            self.session.pause() if self.session.playing else None
            self.session.seek(self._snap(self.time_of(x), event.modifiers()))
            return
        rows = self.rows()
        r = int((y - RULER) // ROW)
        if x <= self.names() and 0 <= r < len(rows):
            _, _, oid, detail = rows[r]
            if x < 44 and not detail:
                self.open.symmetric_difference_update({oid})
                self.updateGeometry()
                self.update()
            else:
                self.session.select((oid,), extend=bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier))
            return
        found = self.hit(x, y)
        extend = bool(event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier))
        if found:
            if extend:
                self.chosen ^= found
            elif not found <= self.chosen:
                self.chosen = found
            if 0 <= r < len(rows) and rows[r][2] not in self.session.selection:
                self.session.select((rows[r][2],))
            if event.button() == Qt.MouseButton.LeftButton and self.session.editable:
                self.drag = dict(kind="keys", x=x, shift=0.0, moved=False)
        else:
            if not extend:
                self.chosen = set()
            if event.button() == Qt.MouseButton.LeftButton and 0 <= r < len(rows):
                self.session.select((rows[r][2],))
        self.update()

    def _snap(self, seconds, mods):
        return seconds if mods & Qt.KeyboardModifier.AltModifier else round(seconds * 20) / 20

    def mouseMoveEvent(self, event):
        x, y = event.position().x(), event.position().y()
        if self.drag is None:
            over = self.session.clip is not None and self.hit(x, y)
            self.setCursor(Qt.CursorShape.SizeHorCursor if over else Qt.CursorShape.ArrowCursor)
            return
        if self.drag["kind"] == "time":
            self.session.seek(self._snap(self.time_of(x), event.modifiers()))
        elif abs(x - self.drag["x"]) > 2 or self.drag["moved"]:
            clip = self.session.clip
            left = self.x_of(0)
            scale = self.span() / max(1.0, self.x_of(self.span()) - left)
            t, k = min(self.chosen)
            first = rig_editor.to_clip(clip.tracks[t], clip.tracks[t].keys[k].time)
            wanted = self._snap(first + (x - self.drag["x"]) * scale, event.modifiers()) - first
            self.drag.update(shift=rig_editor.allowed_shift(clip, self.chosen, wanted), moved=True)
            self.update()

    def mouseReleaseEvent(self, _event):
        drag, self.drag = self.drag, None
        if drag and drag["kind"] == "keys" and drag["moved"] and abs(drag["shift"]) > 1e-9:
            clip, chosen = self.session.clip, set(self.chosen)
            times = {(t, round(clip.tracks[t].keys[k].time, 6)) for t, k in chosen}
            if self._try("Move keys", lambda: rig_editor.move_keys(clip, chosen, drag["shift"])):
                new = self.session.clip
                moved = {(t, round(at + drag["shift"] * (new.tracks[t].speed if new.tracks[t].span else 1), 6))
                         for t, at in times}
                self.chosen = {(t, k) for t, track in enumerate(new.tracks) for k, key in enumerate(track.keys)
                               if any(t == a and abs(key.time - b) < 2e-6 for a, b in moved)}
        self.update()

    def mouseDoubleClickEvent(self, event):
        x, y = event.position().x(), event.position().y()
        rows, r = self.rows(), int((y - RULER) // ROW)
        if self.session.editable and x > self.names() and 0 <= r < len(rows) and not self.hit(x, y):
            at = self._snap(self.time_of(x), event.modifiers())
            self.insert(rows[r][1], at)

    def insert(self, tracks, at):
        def work():
            clip = self.session.clip
            for t in tracks:
                clip = rig_editor.put_key(clip, t, at)
            return clip

        self.chosen = set()
        self._try("Add key", work)

    def add_key(self):
        """Key the selected joints at the current time, starting a track when needed."""
        session = self.session
        if not session.editable or session.clip is None:
            return
        rig, chosen = edit_rig(session.info), set(session.selection)
        joints = [j.object for j in rig.joints if j.object in chosen and j.kind != "fixed"]
        animated = [i for i, t in enumerate(session.clip.tracks) if t.object in chosen]
        if not joints and not animated:
            session.noticed.emit("warning", "Select a joint to add a key.")
            return

        def work():
            clip = session.clip
            for t in animated:
                clip = rig_editor.put_key(clip, t, session.time)
            for oid in joints:
                if rig_editor.joint_track(clip, oid) is None:
                    clip = rig_editor.add_track(clip, oid, session.joint_value(oid), session.time)
            return clip

        self.chosen = set()
        self._try("Add key", work)

    def remove(self):
        if self.chosen and self.session.editable:
            clip, chosen = self.session.clip, set(self.chosen)
            self.chosen = set()
            self._try("Delete keys", lambda: rig_editor.remove_keys(clip, chosen))

    def contextMenuEvent(self, event):
        clip = self.session.clip
        if clip is None:
            return
        menu = QMenu(self)
        free = self.session.editable
        rows, r = self.rows(), int((event.pos().y() - RULER) // ROW)
        menu.addAction("Add key at current time\tK", self.add_key).setEnabled(free)
        menu.addAction("Delete keys\tDel", self.remove).setEnabled(free and bool(self.chosen))
        if 0 <= r < len(rows):
            tracks = rows[r][1]
            sub = menu.addMenu("Interpolation")
            turning = all(clip.tracks[t].property == "rotation_quaternion" for t in tracks)
            seen = all(clip.tracks[t].property == "visibility" for t in tracks)
            kinds = ("step",) if seen else ("step", "slerp") if turning else ("step", "linear", "cubic")
            for kind in kinds:
                act = sub.addAction(kind.capitalize(), lambda kind=kind: self.interpolate(tracks, kind))
                act.setCheckable(True)
                act.setChecked(all(clip.tracks[t].interpolation == kind for t in tracks))
            sub.setEnabled(free)
        menu.exec(event.globalPos())

    def interpolate(self, tracks, kind):
        def work():
            clip = self.session.clip
            for t in tracks:
                clip = rig_editor.set_interpolation(clip, t, kind)
            return clip

        self._try("Interpolation", work)

    def cancel(self):
        self.drag = None
        self.update()

    def event(self, event):
        # Window shortcuts such as Delete act on objects. With keys selected they belong here.
        if event.type() == event.Type.ShortcutOverride and event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Home):
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event):
        key, session = event.key(), self.session
        if key == Qt.Key.Key_Delete:
            self.remove()
        elif key == Qt.Key.Key_K:
            self.add_key()
        elif key == Qt.Key.Key_Escape:
            self.cancel()
        elif key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            step = 0.05 if not event.modifiers() & Qt.KeyboardModifier.ShiftModifier else 0.5
            session.seek(session.time + (step if key == Qt.Key.Key_Right else -step))
        elif key == Qt.Key.Key_Home:
            session.seek(0)
        elif key == Qt.Key.Key_End:
            session.seek(self.span())
        else:
            super().keyPressEvent(event)


class Timeline(QWidget):
    def __init__(self, session):
        super().__init__(objectName="panel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.session = session
        box = QVBoxLayout(self)
        box.setContentsMargins(1, 0, 1, 1)
        box.setSpacing(0)
        self.tracks = Tracks(self)
        scroll = QScrollArea(widgetResizable=True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(self.tracks)
        box.addWidget(scroll)
        # Transport sits over the empty corner beside the ruler.
        self.bar = QWidget(self)
        row = QHBoxLayout(self.bar)
        row.setContentsMargins(12, 0, 0, 0)
        row.setSpacing(3)
        self.play = button("play", tip="Play (Space)", action=lambda: session.play_clip(True), framed=True)
        self.pause = button("pause", tip="Pause (Space)", action=lambda: session.play_clip(False), framed=True)
        self.previous = button("back", tip="Previous key (,)", action=lambda: self.jump(-1), framed=True)
        self.next = button("step", tip="Next key (.)", action=lambda: self.jump(1), framed=True)
        self.time = Number("Time", 0, 1e6, 2, 0.05, suffix=" s")
        self.time.setFixedWidth(64)
        self.time.edited.connect(session.seek)
        for w in (self.play, self.pause, self.previous, self.next, self.time):
            row.addWidget(w)
        self.setMinimumHeight(110)
        for signal in (session.changed, session.selected, session.playback):
            signal.connect(self.refresh)
        self.refresh()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.bar.setGeometry(1, 6, min(self.tracks.names() - 2, self.bar.sizeHint().width()), 36)

    def key_times(self):
        clip = self.session.clip
        if clip is None:
            return []
        return sorted({round(rig_editor.to_clip(t, k.time), 6) for t in clip.tracks for k in t.keys})

    def jump(self, direction):
        """Go to the neighbouring key, or to the end of the clip."""
        now, times = self.session.time, self.key_times()
        if direction > 0:
            self.session.seek(next((t for t in times if t > now + 1e-4), self.tracks.span()))
        else:
            self.session.seek(next((t for t in reversed(times) if t < now - 1e-4), 0.0))

    def refresh(self):
        session, clip = self.session, self.session.clip
        self.time.show_value(session.time)
        self.time.setDecimals(1 if round(session.time, 1) == round(session.time, 3) else 2)
        playing = session.playing == "clip"
        for w in (self.play, self.previous, self.next, self.time):
            w.setEnabled(clip is not None)
        self.play.setEnabled(clip is not None and not playing)
        self.pause.setEnabled(playing)
        if clip:
            valid = {(t, k) for t, track in enumerate(clip.tracks) for k in range(len(track.keys))}
            self.tracks.chosen &= valid
        self.tracks.updateGeometry()
        self.tracks.update()


class Scrubber(QWidget):
    """Ruler of a recorded run with contact marks."""

    moved = Signal(int)

    def __init__(self, session):
        super().__init__()
        self.session = session
        self.setMinimumHeight(74)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Replay position")
        self.setAccessibleDescription("Left and Right step through recorded ticks.")

    def x_of(self, seconds):
        return 28 + (self.width() - 56) * seconds / self.span()

    def span(self):
        run = self.session.run
        return run.time(run.total) if run else self.session.run_settings.ticks * self.session.run_settings.dt

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        run, y = self.session.run, 24
        ruler(p, self.span(), self.x_of(0), self.x_of(self.span()), y, above=False)
        p.setPen(QPen(QColor(theme.MUTED), 1))
        for x in (self.x_of(0), self.x_of(self.span())):
            p.drawLine(QPointF(x, y - 6), QPointF(x, y + 14))
        at = 0.0
        if run:
            p.setPen(QPen(QColor(theme.SELECT_LINE), 4))
            p.drawLine(QPointF(self.x_of(0), y), QPointF(self.x_of(run.time(run.tick)), y))
            for tick, kind, *_ in run.events:
                if kind.endswith("enter"):
                    p.setPen(QPen(QColor(theme.MARK), 2))
                    x = self.x_of(run.time(tick))
                    p.drawLine(QPointF(x, y - 9), QPointF(x, y - 3))
            at = run.time(self.session.run_tick)
        x = self.x_of(at)
        p.setPen(QPen(QColor(theme.ACCENT), 2))
        p.drawLine(QPointF(x, y - 8), QPointF(x, y + 16))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.ACCENT if run else theme.DIM))
        p.drawRect(QRectF(x - 6, y - 14, 12, 12))

    def _seek(self, event):
        run = self.session.run
        if run:
            seconds = (event.position().x() - 28) / max(1, self.width() - 56) * self.span()
            self.moved.emit(round(seconds / run.settings.dt))

    def mousePressEvent(self, event):
        self.setFocus()
        self._seek(event)

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._seek(event)

    def keyPressEvent(self, event):
        steps = {Qt.Key.Key_Left: -1, Qt.Key.Key_Right: 1, Qt.Key.Key_PageUp: -10, Qt.Key.Key_PageDown: 10}
        if event.key() in steps and self.session.run:
            self.moved.emit(self.session.run_tick + steps[event.key()])
        else:
            super().keyPressEvent(event)


class Replay(QWidget):
    def __init__(self, session):
        super().__init__(objectName="panel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.session = session
        box = QVBoxLayout(self)
        box.setContentsMargins(14, 10, 14, 6)
        row = QHBoxLayout()
        row.setSpacing(7)
        self.play = button("play", tip="Run or resume (Space)", action=session.play_run, framed=True)
        self.pause = button("pause", tip="Pause (Space)", action=session.pause, framed=True)
        self.step = button("step", tip="Step one tick (.)", action=session.step_run, framed=True)
        self.first = button("back", tip="Go to the start", action=lambda: session.scrub(0), framed=True)
        self.last = button("step", tip="Go to the last recorded tick",
                           action=lambda: session.scrub(session.run.tick), framed=True)
        self.clock = QLabel()
        self.clock.setContentsMargins(26, 0, 0, 0)
        self.hint = QLabel(objectName="note")
        for w in (self.play, self.pause, self.step, self.first, self.last, self.clock):
            row.addWidget(w)
        row.addStretch()
        row.addWidget(self.hint)
        box.addLayout(row)
        self.scrubber = Scrubber(session)
        self.scrubber.moved.connect(session.scrub)
        box.addWidget(self.scrubber)
        box.addStretch()
        for signal in (session.playback, session.changed):
            signal.connect(self.refresh)
        self.refresh()

    def refresh(self):
        session, run = self.session, self.session.run
        dt = session.run_settings.dt
        at = session.run_tick * dt if run else 0.0
        self.clock.setText(f"{at:.3f} s / {self.scrubber.span():.3f} s")
        ready = session.asset is not None
        self.play.setEnabled(ready and session.playing != "run")
        self.pause.setEnabled(session.playing == "run")
        self.step.setEnabled(ready and (run is None or session.run_tick < run.total))
        self.first.setEnabled(run is not None)
        self.last.setEnabled(run is not None)
        if session.building is not None:
            text = "Preparing the physics"
        elif run is None:
            text = "Nothing recorded yet"
        elif session.run_tick < run.tick:
            text = f"Replay of tick {session.run_tick} of {run.tick}"
        else:
            text = f"Tick {run.tick} of {run.total}"
            if session.playing == "run" and session.pace is not None and session.pace < 0.9:
                text += f", {session.pace:.2f} × real time"
        self.hint.setText(text)
        self.scrubber.update()
