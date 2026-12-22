"""Line and interval charts of measured values, with a reading under the pointer."""

from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFontMetrics, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QToolTip, QWidget

from ..shell import theme

# Checked for colour-blind separation and contrast against the panel colour.
COLOURS = {"policy": "#1baf7a", "reference": "#c98500", "random": "#9085e9"}
NAMES = {"policy": "Policy", "reference": "Reference", "random": "Random"}


@dataclass(frozen=True)
class Series:
    name: str
    colour: str
    xs: tuple
    ys: tuple
    thin: bool = False  # secondary measurements of the same entity
    lows: tuple = ()
    highs: tuple = ()
    level: bool = False  # one value that holds for the whole axis


def ticks(low, high, count=4):
    """Round values that cover a range."""
    span = high - low or 1.0
    raw = span / count
    unit = 10 ** np.floor(np.log10(raw))
    step = next(m * unit for m in (1, 2, 5, 10) if m * unit >= raw * 0.999)
    first = np.ceil(low / step - 1e-9) * step
    return [float(v) + 0.0 for v in np.round(np.arange(first, high + step * 1e-6, step), 12)]


class Chart(QWidget):
    def __init__(self, title, unit="", bounds=None, empty="Nothing measured yet."):
        super().__init__()
        self.title, self.unit, self.bounds, self.empty = title, unit, bounds, empty
        self.setMouseTracking(True)
        self.setMinimumSize(200, 120)
        self.setAccessibleName(title)

    def text(self, value):
        return f"{value:.0%}" if self.unit == "%" else f"{value:.2f}{self.unit}"

    def frame(self, p):
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QColor(theme.TEXT))
        p.drawText(QRectF(10, 4, self.width() - 20, 18), Qt.AlignmentFlag.AlignVCenter, self.title)

    def nothing(self, p, area):
        p.setPen(QColor(theme.MUTED))
        p.drawText(area, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.empty)

    def legend(self, p, rows, top):
        """Colour keys in text colours. Returns the space used."""
        x, metrics = 10, QFontMetrics(p.font())
        for name, colour, thin in rows:
            p.setPen(QPen(QColor(colour), 1 if thin else 2))
            p.drawLine(QPointF(x, top + 9), QPointF(x + 14, top + 9))
            p.setPen(QColor(theme.MUTED))
            p.drawText(QPointF(x + 19, top + 13), name)
            x += 34 + metrics.horizontalAdvance(name)
        return 20

    def leaveEvent(self, _event):
        self.mouse = None
        self.update()


class Lines(Chart):
    """Values against one common axis. One vertical scale per chart."""

    def __init__(self, title, axis, unit="", bounds=None, empty="Nothing measured yet."):
        super().__init__(title, unit, bounds, empty)
        self.axis, self.series, self.mouse = axis, (), None

    def show_series(self, series):
        self.series = tuple(s for s in series if len(s.xs))
        self.update()

    def scale(self):
        xs = [x for s in self.series for x in s.xs]
        ys = [y for s in self.series for y in (*s.ys, *s.lows, *s.highs)]
        x0, x1 = min(xs), max(xs)
        if x0 == x1:
            x0, x1 = x0 - 0.5, x1 + 0.5
        if self.bounds:
            return x0, x1, *self.bounds
        y0, y1 = min(ys), max(ys)
        pad = (y1 - y0) * 0.08 or 0.5
        return x0, x1, y0 - pad, y1 + pad

    def paintEvent(self, _event):
        p = QPainter(self)
        self.frame(p)
        if not self.series:
            self.nothing(p, QRectF(10, 24, self.width() - 20, self.height() - 34))
            return
        top = 24 + (self.legend(p, [(s.name, s.colour, s.thin) for s in self.series], 22) if len(self.series) > 1 else 0)
        area = self.area = QRectF(48, top + 4, max(10, self.width() - 64), max(10, self.height() - top - 40))
        x0, x1, y0, y1 = self.range = self.scale()

        def place(x, y):
            return QPointF(area.left() + (x - x0) / (x1 - x0) * area.width(),
                           area.bottom() - (y - y0) / (y1 - y0) * area.height())

        for value in ticks(y0, y1, max(2, int(area.height() // 34))):
            at = place(x0, value).y()
            p.setPen(QPen(QColor(theme.LINE), 1))
            p.drawLine(QPointF(area.left(), at), QPointF(area.right(), at))
            p.setPen(QColor(theme.MUTED))
            p.drawText(QRectF(0, at - 8, 42, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                       f"{value:.0%}" if self.unit == "%" else f"{value:g}")
        for value in ticks(x0, x1, max(2, int(area.width() // 90))):
            at = place(value, y0).x()
            p.drawText(QRectF(at - 40, area.bottom() + 3, 80, 16), Qt.AlignmentFlag.AlignCenter, f"{value:g}")
        p.drawText(QRectF(area.left(), area.bottom() + 17, area.width(), 16), Qt.AlignmentFlag.AlignRight, self.axis)
        for s in self.series:
            points = [place(x, y) for x, y in zip(s.xs, s.ys)]
            colour = QColor(s.colour)
            for x, low, high in zip(s.xs, s.lows, s.highs):
                p.setPen(QPen(colour, 1))
                p.drawLine(place(x, low), place(x, high))
            if s.thin:
                colour.setAlphaF(0.55)
            p.setPen(QPen(colour, 1 if s.thin else 2))
            p.drawPolyline(QPolygonF(points))
            if not s.thin and not s.level and len(points) <= 80:
                p.setPen(QPen(QColor(theme.PANEL), 1.5))
                p.setBrush(colour)
                for point in points:
                    p.drawEllipse(point, 4, 4)
                p.setBrush(Qt.BrushStyle.NoBrush)
        if self.mouse is not None:
            p.setPen(QPen(QColor(theme.DIM), 1))
            at = place(self.mouse, y0).x()
            p.drawLine(QPointF(at, area.top()), QPointF(at, area.bottom()))

    def reading(self, x):
        """What every series measured nearest to a position on the axis."""
        near = min((v for s in self.series for v in s.xs), key=lambda v: abs(v - x))
        rows = [f"{self.axis} {near:g}"]
        for s in self.series:
            i = min(range(len(s.xs)), key=lambda i: abs(s.xs[i] - near))
            if s.xs[i] == near or s.level:
                rows.append(f"{s.name}: {self.text(s.ys[i])}")
        return near, "\n".join(rows)

    def mouseMoveEvent(self, event):
        if not self.series or not hasattr(self, "area"):
            return
        x0, x1 = self.range[:2]
        x = x0 + (event.position().x() - self.area.left()) / self.area.width() * (x1 - x0)
        self.mouse, text = self.reading(x)
        QToolTip.showText(event.globalPosition().toPoint(), text, self)
        self.update()


class Dots(Chart):
    """One measured value per row, with its interval where there is one."""

    def __init__(self, title, unit="", bounds=None, empty="Nothing measured yet."):
        super().__init__(title, unit, bounds, empty)
        self.rows, self.mouse = (), None

    def show_rows(self, rows):
        """`rows` holds (label, controller, value, low or None, high or None)."""
        self.rows = tuple(rows)
        self.setMinimumHeight(74 + 24 * len(self.rows))
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        self.frame(p)
        if not self.rows:
            self.nothing(p, QRectF(10, 24, self.width() - 20, self.height() - 34))
            return
        kinds = list(dict.fromkeys(r[1] for r in self.rows))
        top = 26 + (self.legend(p, [(NAMES[k], COLOURS[k], False) for k in kinds], 22) if len(kinds) > 1 else 0)
        metrics = QFontMetrics(p.font())
        left = min(self.width() * 0.4, 20 + max(metrics.horizontalAdvance(r[0]) for r in self.rows))
        area = QRectF(left, top, max(10, self.width() - left - 60), max(10, self.height() - top - 24))
        if self.bounds:
            low, high = self.bounds
        else:
            values = [v for r in self.rows for v in r[2:] if v is not None]
            low, high = min(0.0, *values), max(0.0, *values)
            high = high if high > low else low + 1
        height = min(30, area.height() / len(self.rows))
        self.lines = []

        def place(v):
            return area.left() + (v - low) / (high - low) * area.width()

        for value in ticks(low, high, max(2, int(area.width() // 80))):
            p.setPen(QPen(QColor(theme.LINE), 1))
            p.drawLine(QPointF(place(value), top), QPointF(place(value), top + height * len(self.rows)))
            p.setPen(QColor(theme.MUTED))
            p.drawText(QRectF(place(value) - 40, top + height * len(self.rows) + 2, 80, 16),
                       Qt.AlignmentFlag.AlignCenter, f"{value:.0%}" if self.unit == "%" else f"{value:g}")
        for i, (label, kind, value, a, b) in enumerate(self.rows):
            y = top + height * (i + 0.5)
            self.lines.append((y - height / 2, y + height / 2))
            p.setPen(QColor(theme.TEXT))
            p.drawText(QRectF(10, y - 9, left - 18, 18), Qt.AlignmentFlag.AlignVCenter,
                       metrics.elidedText(label, Qt.TextElideMode.ElideRight, int(left - 18)))
            colour = QColor(COLOURS[kind])
            if a is not None:
                p.setPen(QPen(colour, 2))
                p.drawLine(QPointF(place(a), y), QPointF(place(b), y))
            p.setPen(QPen(QColor(theme.PANEL), 1.5))
            p.setBrush(colour)
            p.drawEllipse(QPointF(place(value), y), 5, 5)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QColor(theme.MUTED))
            end = place(max(value, b if b is not None else value))
            p.drawText(QPointF(end + 9, y + 4), self.text(value))

    def reading(self, index):
        label, kind, value, a, b = self.rows[index]
        text = f"{label}, {NAMES[kind].lower()}: {self.text(value)}"
        return text + (f"\n95 % interval {self.text(a)} to {self.text(b)}" if a is not None else "")

    def mouseMoveEvent(self, event):
        y = event.position().y()
        for i, (a, b) in enumerate(getattr(self, "lines", ())[:len(self.rows)]):
            if a <= y < b:
                QToolTip.showText(event.globalPosition().toPoint(), self.reading(i), self)
                return
        QToolTip.hideText()
