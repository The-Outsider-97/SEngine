"""Measured values of the current physics run."""

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QHBoxLayout, QHeaderView, QTreeWidget, QTreeWidgetItem, QWidget

from ..shell import theme

ROWS = 500  # newest events in the table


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
        stats = run.stats
        every = max(1, len(stats) // 600)  # one point for each pixel is enough
        values = np.array([max(s.kinetic for s in stats[i:i + every]) for i in range(0, len(stats), every)])
        top = max(run.peak.kinetic, 1e-9)
        p.setPen(QColor(theme.MUTED))
        p.drawText(QRectF(0, area.top() - 8, 54, 16), Qt.AlignmentFlag.AlignRight, f"{top:.3g}")
        p.drawText(QRectF(0, area.bottom() - 10, 54, 16), Qt.AlignmentFlag.AlignRight, "0")
        p.drawText(QRectF(area.left(), area.bottom() + 4, area.width(), 16), Qt.AlignmentFlag.AlignRight,
                   f"{run.time(run.total):.1f} s")
        x = area.left() + np.arange(len(values)) * every / run.total * area.width()
        y = area.bottom() - values / top * (area.height() - 4)
        p.setPen(QPen(QColor(theme.ACCENT), 2))
        p.drawPolyline(QPolygonF([QPointF(a, b) for a, b in zip(x, y)]))
        at = area.left() + self.session.run_tick / run.total * area.width()
        p.setPen(QPen(QColor(theme.MARK), 1))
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
        self.count, self.source = 0, None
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
        self.refresh()

    def rows(self):
        run, tick = self.session.run, self.session.run_tick
        now, peak, ran = run.stats[tick], run.peak, max(1, run.tick)
        yield "Tick", f"{tick}", f"{run.tick}"
        yield "Contacts", now.contacts, peak.contacts
        found = run.touching(tick)
        if found is not None:
            yield "Contact force", f"{max((np.linalg.norm(f) for _, f, _, _ in found), default=0):.2f} N", \
                f"{run.hardest:.2f} N"
        yield "Penetration", f"{now.depth * 1000:.3f} mm", f"{peak.depth * 1000:.3f} mm"
        yield "Kinetic energy", f"{now.kinetic:.4f} J", f"{peak.kinetic:.4f} J"
        yield "Potential energy", f"{now.potential:.4f} J", f"{peak.potential:.4f} J"
        yield "Step time", f"{now.step_ns / 1e6:.3f} ms", f"{peak.step_ns / 1e6:.3f} ms"
        yield "Mean step time", f"{run.busy / ran / 1e6:.3f} ms", ""
        if self.session.pace is not None:
            yield "Speed", f"{self.session.pace:.2f} × real time", ""
        yield "Bodies", len(run.parts), ""
        c = run.conditions
        yield "Help from outside", str(c), ""
        if run.work:
            yield "Work of the motors", f"{run.work:.3f} J", ""
        if c.help:
            yield "Work of the help", f"{run.help_work:.3f} J", ""
        yield "Contact and solver", f"{c.contact} friction cone, {c.solver}, {c.substeps} steps in a tick", ""
        if self.session.run_settings.scenario == "articulated":
            for oid in self.session.selection:
                found = run.joint(tick, oid)
                if found:
                    name = self.session.object(oid).name
                    yield f"{name} value", f"{found[0]:.4f}", ""
                    yield f"{name} rate", f"{found[1]:.4f}", ""
                    yield f"{name} effort", f"{found[2]:.3f}", ""

    def refresh(self):
        if not self.isVisible():
            return
        run = self.session.run
        self.table.clear()
        if run:
            for row in self.rows():
                self.table.addTopLevelItem(QTreeWidgetItem([str(v) for v in row]))
        events = run.events if run else []
        if self.source is not events:
            self.source, self.count = events, 0
            self.events.clear()
        if len(events) > self.count:
            fresh = events[max(self.count, len(events) - ROWS):]
            self.count += len(events) - self.count
            for tick, kind, a, b in fresh:
                names = " · ".join(self.session.object(o).name for o in (a, b))
                self.events.addTopLevelItem(QTreeWidgetItem(
                    [f"{run.time(tick):.3f} s", kind.replace(".", " ").capitalize(), names]))
            while self.events.topLevelItemCount() > ROWS:
                self.events.takeTopLevelItem(0)
            self.events.scrollToBottom()
        self.plot.update()
