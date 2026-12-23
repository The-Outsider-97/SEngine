"""Live engine log, and diagnostics read from the open services."""

import logging
from collections import deque
from html import escape

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QApplication, QHBoxLayout, QHeaderView, QLineEdit, QPlainTextEdit, QTreeWidget, QTreeWidgetItem,
    QVBoxLayout, QWidget,
)

from ..shell import theme
from .fields import Choice, button

COLOUR = {logging.WARNING: theme.ACCENT_INK, logging.ERROR: theme.DANGER, logging.CRITICAL: theme.DANGER}


class Relay(QObject):
    record = Signal(int, str)


class Feed(logging.Handler):
    """Carries log records from any thread to the interface."""

    def __init__(self):
        super().__init__(logging.INFO)
        self.relay = Relay()
        self.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-7s  %(name)s  %(message)s", "%H:%M:%S"))

    def emit(self, record):
        try:
            self.relay.record.emit(record.levelno, self.format(record))
        except RuntimeError:
            pass  # the window closed while another thread was still logging


class Console(QWidget):
    def __init__(self, feed):
        super().__init__(objectName="panel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.lines = deque(maxlen=5000)
        box = QVBoxLayout(self)
        box.setContentsMargins(8, 6, 8, 6)
        row = QHBoxLayout()
        self.level = Choice("Log level")
        self.level.fill([("All messages", logging.INFO), ("Warnings and errors", logging.WARNING),
                         ("Errors only", logging.ERROR)], logging.INFO)
        self.level.setMaximumWidth(190)
        self.level.chosen.connect(self.rebuild)
        self.search = QLineEdit(placeholderText="Filter…", clearButtonEnabled=True)
        self.search.setAccessibleName("Filter messages")
        self.search.setMaximumWidth(260)
        self.search.textChanged.connect(self.rebuild)
        row.addWidget(self.level)
        row.addWidget(self.search)
        row.addStretch()
        row.addWidget(button("file", "Copy", tip="Copy the shown messages", action=self.copy))
        row.addWidget(button("trash", "Clear", tip="Clear the console", action=self.clear))
        box.addLayout(row)
        self.text = QPlainTextEdit(readOnly=True)
        self.text.setMaximumBlockCount(5000)
        self.text.setAccessibleName("Console messages")
        self.text.setStyleSheet("font-family: 'Cascadia Mono', Consolas, 'DejaVu Sans Mono', monospace; font-size: 12px;")
        box.addWidget(self.text)
        feed.relay.record.connect(self.add, Qt.ConnectionType.QueuedConnection)

    def _show(self, level, text):
        if level >= self.level.currentData() and self.search.text().lower() in text.lower():
            colour = COLOUR.get(level, theme.TEXT)
            self.text.appendHtml(f'<span style="color:{colour}; white-space:pre">{escape(text)}</span>')

    def add(self, level, text):
        self.lines.append((level, text))
        self._show(level, text)

    def rebuild(self, *_):
        self.text.clear()
        for level, text in self.lines:
            self._show(level, text)

    def clear(self):
        self.lines.clear()
        self.text.clear()

    def copy(self):
        QApplication.clipboard().setText(self.text.toPlainText())


class Diagnostics(QTreeWidget):
    """Facts from the worker, the compiler and the renderer. Nothing here is estimated."""

    def __init__(self, session, viewport):
        super().__init__(objectName="panel")
        self.session, self.viewport = session, viewport
        self.setColumnCount(2)
        self.setHeaderLabels(["Item", "Value"])
        self.header().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.setAccessibleName("Diagnostics")
        for signal in (session.changed, session.connection, session.opened, session.files):
            signal.connect(self.refresh)
        viewport.ready.connect(self.refresh)
        self.refresh()

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh()

    def refresh(self):
        if not self.isVisible():
            return
        closed = {self.topLevelItem(i).text(0) for i in range(self.topLevelItemCount())
                  if not self.topLevelItem(i).isExpanded()}
        self.clear()
        for title, rows in self.report():
            top = QTreeWidgetItem([title])
            self.addTopLevelItem(top)
            for name, value in rows:
                item = QTreeWidgetItem([name, str(value)])
                item.setToolTip(1, str(value))
                top.addChild(item)
            top.setExpanded(title not in closed)

    def report(self):
        session = self.session
        info, asset, worker = session.info, session.asset, session.worker
        if info:
            rows = [("File", session.path or "Not saved"), ("Document", info.document), ("Revision", info.revision),
                    ("SGEO version", info.version), ("SHA-256", info.sha256), ("Unit", info.unit),
                    ("Objects", len(info.objects)), ("Materials", len(info.materials))]
            rows += [("Finding", d) for d in dict.fromkeys(info.diagnostics)]
            rows += [("Not editable here", e) for e in info.exclusions]
            yield "Document", rows
        if asset:
            surfaces = asset.index.surfaces
            yield "Compiled asset", [
                ("Triangles", f"{sum(s.triangles for s in surfaces):,}"),
                ("Vertices", f"{sum(s.vertices for s in surfaces):,}"),
                ("Meshes", len(asset.buffers)), ("Textures", len(asset.textures)), ("Cache key", asset.index.key)]
        level, text = session.worker_state()
        rows = [("State", text)]
        if worker:
            rows += [("SLAI commit", worker.hello.commit), ("Restarts", worker.restarts)]
            if worker.report is not None:
                for name, value in worker.report.model_dump(mode="json").items():
                    rows.append((name.replace("_", " ").capitalize(), value))
        yield "SLAI worker", rows
        gl = self.viewport.info
        yield "Renderer", [("Device", gl.get("GL_RENDERER", self.viewport.error or "Starting")),
                           ("OpenGL", gl.get("GL_VERSION", "")),
                           ("Last frame", f"{self.viewport.frame_ms:.1f} ms")]
        if session.project:
            m = session.project.manifest
            yield "Project", [("Folder", session.project.root), ("Project", m.project), ("Revision", m.revision),
                              ("Checkpoints", len(m.artifacts)),
                              ("Stored", f"{sum(a.size for a in m.artifacts) / 1e6:.1f} MB")]
