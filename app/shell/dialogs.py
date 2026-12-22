"""Dialogs for projects and the SLAI connection."""

import re
import secrets
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton,
    QVBoxLayout, QWidget,
)

from ...utils import host
from ...utils.engine_errors import classify
from ..panels.fields import Choice, button, note
from .session import Connection

SHORTCUTS = """
<table cellspacing="6">
<tr><td><b>Q / W / E / R</b></td><td>Select, move, rotate, scale</td></tr>
<tr><td><b>X</b></td><td>Local or world handles</td></tr>
<tr><td><b>F / Home</b></td><td>Frame the selection, whole scene</td></tr>
<tr><td><b>Right drag, Alt+drag</b></td><td>Orbit</td></tr>
<tr><td><b>Middle drag</b></td><td>Pan</td></tr>
<tr><td><b>Wheel, + and −</b></td><td>Zoom</td></tr>
<tr><td><b>Arrow keys</b></td><td>Orbit, with Shift pan</td></tr>
<tr><td><b>Ctrl while dragging</b></td><td>Snap to 5 cm, 5° or 0.1</td></tr>
<tr><td><b>Click again</b></td><td>Select a part inside the selected object</td></tr>
<tr><td><b>Alt+click</b></td><td>Select exactly what is under the pointer</td></tr>
<tr><td><b>Esc</b></td><td>Cancel a drag, or clear the selection</td></tr>
<tr><td><b>Space</b></td><td>Play or pause</td></tr>
<tr><td><b>. and ,</b></td><td>Next and previous key or tick</td></tr>
<tr><td><b>K</b></td><td>Add a key at the current time</td></tr>
<tr><td><b>H</b></td><td>Hide or show in the view</td></tr>
<tr><td><b>F5 / F6 / Shift+F5</b></td><td>Start, pause or stop the run, job or round</td></tr>
<tr><td><b>Ctrl+1 to Ctrl+6</b></td><td>Scene, Rigging, Simulation, Training, Game, Experiment</td></tr>
<tr><td><b>F11</b></td><td>Large viewport</td></tr>
</table>
"""


class PathField(QWidget):
    def __init__(self, title, value, folder=False, pattern=""):
        super().__init__()
        self.title, self.folder, self.pattern = title, folder, pattern
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.text = QLineEdit(str(value) if value else "")
        self.text.setMinimumWidth(380)
        self.text.setAccessibleName(title)
        row.addWidget(self.text, 1)
        row.addWidget(button("folder", tip=f"Choose {title.lower()}", action=self.browse, framed=True))

    def browse(self):
        start = self.text.text() or str(Path.home())
        if self.folder:
            chosen = QFileDialog.getExistingDirectory(self, self.title, start)
        else:
            chosen, _ = QFileDialog.getOpenFileName(self, self.title, start, self.pattern)
        if chosen:
            self.text.setText(str(Path(chosen)))

    def path(self):
        text = self.text.text().strip()
        return Path(text).expanduser().resolve() if text else None


class ProjectDialog(QDialog):
    """Name, place and starting content of a new project."""

    def __init__(self, parent, folder):
        super().__init__(parent)
        self.setWindowTitle("New project")
        box = QVBoxLayout(self)
        form = QFormLayout()
        self.name = QLineEdit("Articulated test cell", maxLength=80)
        self.folder = PathField("Location", folder, folder=True)
        self.template = Choice("Template")
        self.template.fill([("Articulated test cell", "test-cell"), ("Empty scene", "empty")], "test-cell")
        form.addRow("Name", self.name)
        form.addRow("Location", self.folder)
        form.addRow("Start with", self.template)
        box.addLayout(form)
        self.problem = note(name="error")
        box.addWidget(self.problem)
        self.buttons = QDialogButtonBox()
        self.create = self.buttons.addButton("Create project", QDialogButtonBox.ButtonRole.AcceptRole)
        self.create.setDefault(True)
        self.buttons.addButton(QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        box.addWidget(self.buttons)
        self.name.textChanged.connect(self.check)
        self.folder.text.textChanged.connect(self.check)
        self.check()

    def root(self):
        parent, name = self.folder.path(), self.name.text().strip()
        return parent / name if parent and name else None

    def check(self):
        root, text = self.root(), ""
        if root is None:
            text = "Enter a name and a location."
        elif re.search(r'[<>:"/\\|?*\x00-\x1f]', self.name.text()) or self.name.text().strip().endswith("."):
            text = "The name contains a character that folders cannot use."
        elif root.exists():
            text = "A folder with this name already exists there."
        self.problem.setText(text)
        self.create.setEnabled(not text)


class ConnectionDialog(QDialog):
    """The trusted inputs of the isolated SLAI worker."""

    def __init__(self, parent, link, folder):
        super().__init__(parent)
        self.keys = folder / "keys"
        self.setWindowTitle("SLAI connection")
        box = QVBoxLayout(self)
        box.addWidget(note("SEngine runs SLAI in its own process with its own Python environment. "
                           "These settings stay on this computer and are never read from a project."))
        form = QFormLayout()
        self.root = PathField("SLAI checkout", link.root, folder=True)
        self.python = PathField("Worker Python", link.python, pattern="Python (python*)")
        self.key = PathField("Governance key", link.key)
        self.state = PathField("Worker data (optional)", link.state, folder=True)
        for field in (self.root, self.python, self.key, self.state):
            form.addRow(field.title, field)
        box.addLayout(form)
        self.make = QPushButton("Create a new key")
        self.make.setToolTip("Writes a random key that only your user account can read.")
        self.make.clicked.connect(self.create_key)
        box.addWidget(self.make, alignment=Qt.AlignmentFlag.AlignLeft)
        self.problem = QLabel(objectName="error")
        box.addWidget(self.problem)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.finish)
        buttons.rejected.connect(self.reject)
        box.addWidget(buttons)

    def create_key(self):
        """A new file every time, so an existing key is never replaced."""
        try:
            host.private_directory(self.keys, parents=True, exist_ok=True)
            path = self.keys / f"governance-{secrets.token_hex(4)}.key"
            with open(path, "x", encoding="ascii", opener=private) as stream:
                stream.write(secrets.token_hex(32))
        except Exception as exc:
            self.problem.setText(str(classify(exc)))
            return
        self.key.text.setText(str(path.resolve()))

    def link(self):
        python = self.python.text.text().strip()
        return Connection(root=self.root.path(), python=Path(python).expanduser().absolute() if python else None,
                          key=self.key.path(), state=self.state.path())

    def finish(self):
        problem = self.link().missing()
        self.problem.setText(problem or "")
        if problem is None:
            self.accept()


def private(path, flags):
    import os

    return os.open(path, flags, 0o600)
