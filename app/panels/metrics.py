"""Measured values of the current physics run."""

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QHBoxLayout, QHeaderView, QTreeWidget, QTreeWidgetItem, QWidget

from ..shell import theme


class Plot(QWidget):
    """Kinetic energy against time, straight from the recording."""

    def __init__(self, session):
        super().__init__()
        self.session = session
        self.setMinimumWidth(220)
        self.setAccessibleName("Kinetic energy over time")

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        run = self.session.run
        area = QRectF(60, 26, max(10, self.width() - 78), max(10, self.height() - 52))
        p.setPen(QColor(theme.TEXT))
        p.drawText(QRectF(8, 4, 300, 18), Qt.AlignmentFlag.AlignVCenter, "Kinetic energy (J)")
        p.setPen(QPen(QColor(theme.LINE), 1))
        p.drawRect(area)
        if run is None:
            p.setPen(QColor(theme.MUTED))
            p.drawText(area, Qt.AlignmentFlag.AlignCenter, "Run the simulation to record values.")
            return
        values = np.array([s.kinetic for s in run.stats])
        top = max(values.max(), 1e-9)
        p.setPen(QColor(theme.MUTED))
        p.drawText(QRectF(0, area.top() - 8, 54, 16), Qt.AlignmentFlag.AlignRight, f"{top:.3g}")
        p.drawText(QRectF(0, area.bottom() - 10, 54, 16), Qt.AlignmentFlag.AlignRight, "0")
        p.drawText(QRectF(area.left(), area.bottom() + 4, area.width(), 16), Qt.AlignmentFlag.AlignRight,
                   f"{run.time(run.total):.1f} s")
        x = area.left() + np.arange(len(values)) / run.total * area.width()
        y = area.bottom() - values / top * (area.height() - 4)
        p.setPen(QPen(QColor(theme.ACCENT), 2))
        p.drawPolyline(QPolygonF([QPointF(a, b) for a, b in zip(x, y)]))
        at = x[min(self.session.run_tick, len(x) - 1)]
        p.setPen(QPen(QColor(theme.AMBER), 1))
        p.drawLine(QPointF(at, area.top()), QPointF(at, area.bottom()))


class Metrics(QWidget):
    def __init__(self, session):
        super().__init__(objectName="panel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.session = session
        row = QHBoxLayout(self)
        row.setContentsMargins(6, 6, 6, 6)
        self.table = self._tree(["Metric", "At this tick", "Peak"], "Run metrics")
        self.plot = Plot(session)
        self.events = self._tree(["Time", "Event", "Objects"], "Contact events")
        row.addWidget(self.table, 3)
        row.addWidget(self.plot, 3)
        row.addWidget(self.events, 4)
        self.count = -1
        session.playback.connect(self.refresh)

    @staticmethod
    def _tree(headers, name):
        out = QTreeWidget()
        out.setHeaderLabels(headers)
        out.setRootIsDecorated(False)
        out.setAccessibleName(name)
        out.header().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        out.setStyleSheet("QTreeView::item { min-height: 22px; font-size: 13px; }")
        return out

    def showEvent(self, event):
        super().showEvent(event)
        self.count = -1
        self.refresh()

    def rows(self):
        run, tick = self.session.run, self.session.run_tick
        now, all_ = run.stats[tick], run.stats
        steps = np.array([s.step_ns for s in all_[1:]] or [0]) / 1e6
        yield "Tick", f"{tick}", f"{run.tick}"
        yield "Contacts", now.contacts, max(s.contacts for s in all_)
        yield "Penetration", f"{now.depth * 1000:.3f} mm", f"{max(s.depth for s in all_) * 1000:.3f} mm"
        yield "Kinetic energy", f"{now.kinetic:.4f} J", f"{max(s.kinetic for s in all_):.4f} J"
        yield "Potential energy", f"{now.potential:.4f} J", f"{max(s.potential for s in all_):.4f} J"
        yield "Step time", f"{now.step_ns / 1e6:.3f} ms", f"{steps.max():.3f} ms"
        yield "Mean step time", f"{steps.mean():.3f} ms", ""
        yield "Bodies", len(run.parts), ""

    def refresh(self):
        if not self.isVisible():
            return
        run = self.session.run
        self.table.clear()
        if run:
            for row in self.rows():
                self.table.addTopLevelItem(QTreeWidgetItem([str(v) for v in row]))
        count = (id(run), len(run.events)) if run else 0
        if count != self.count:
            self.count = count
            self.events.clear()
            for tick, kind, a, b in run.events if run else ():
                names = " · ".join(self.session.object(o).name for o in (a, b))
                self.events.addTopLevelItem(QTreeWidgetItem(
                    [f"{run.time(tick):.3f} s", kind.replace(".", " ").capitalize(), names]))
            self.events.scrollToBottom()
        self.plot.update()
