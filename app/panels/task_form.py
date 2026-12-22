"""Task choice and its physics. Training, experiments and play share these values."""

from PySide6.QtWidgets import QHeaderView, QSizePolicy, QTreeWidget, QTreeWidgetItem

from ...domain.contracts.environment import AuthoredParameters
from ...utils.engine_errors import EngineError, classify
from .fields import Choice, Number, Section, note

FIELDS = {  # label, suffix, decimals, step
    "tolerance": ("Tolerance", " m", 3, 0.01), "payload": ("Payload", " kg", 2, 0.5),
    "gravity": ("Gravity", " m/s²", 2, 0.1), "torque": ("Motor strength", " ×", 2, 0.05),
    "noise": ("Sensor noise", " rad", 3, 0.005), "force": ("Push force", " N", 2, 0.5),
    "mass": ("Mass", " ×", 2, 0.1), "friction": ("Friction", " ×", 2, 0.1),
    "strength": ("Motor strength", " ×", 2, 0.05), "spread": ("Random start", " ×", 2, 0.1),
    "latency": ("Action delay", " decisions", 0, 1), "horizon": ("Decisions", "", 0, 5),
}


WHOLE = ("horizon", "latency")


def fact(name, value, task):
    """(label, text) of one parameter in a list of facts."""
    label, suffix, _, _ = FIELDS[name]
    if name == "noise" and task == "authored":  # one value for sensors of every unit
        return label, f"{value:.1%} of the scale"
    if name == "tolerance" and task == "authored":
        suffix = " m or rad"
    return label, f"{value:.4g}{suffix}"


def limits(model, name):
    """Allowed range of a contract field."""
    found = model.model_fields[name].metadata
    low = next(getattr(m, a) for m in found for a in ("ge", "gt") if hasattr(m, a))
    high = next((getattr(m, a) for m in found for a in ("le", "lt") if hasattr(m, a)), 1e6)
    return low, high


def elastic(label):
    """A line whose length never widens the window."""
    label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    return label


def table(headers, name, stretch=0):
    out = QTreeWidget()
    out.setHeaderLabels(headers)
    out.setRootIsDecorated(False)
    out.setUniformRowHeights(True)
    out.setAccessibleName(name)
    out.header().setStretchLastSection(False)
    out.header().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    out.header().setSectionResizeMode(stretch, QHeaderView.ResizeMode.Stretch)
    out.setStyleSheet("QTreeView::item { min-height: 24px; font-size: 13px; }")
    return out


def fill(tree, rows):
    """Replace the rows. `rows` holds (texts, data)."""
    tree.clear()
    for texts, data in rows:
        item = QTreeWidgetItem([str(t) for t in texts])
        item.setData(0, 0x0100, data)
        for i in range(len(texts)):
            item.setToolTip(i, str(texts[i]))
        tree.addTopLevelItem(item)


class TaskSection(Section):
    def __init__(self, studio):
        super().__init__("Task")
        self.studio = studio
        self.task = Choice("Task")
        self.task.fill(studio.tasks(), studio.task)
        self.task.chosen.connect(studio.choose)
        self.form.addRow(self.task)
        self.boxes, self.labels, self.shown = {}, {}, None
        self.about = note()
        self.form.addRow(self.about)
        studio.changed.connect(self.refresh)
        studio.listed.connect(self.refresh)
        studio.bench.changed.connect(self.refresh)
        for signal in (studio.trained, studio.tested, studio.played):
            signal.connect(self.lock)
        self.refresh()

    def change(self, name, value):
        try:
            self.studio.tune(**{name: int(value) if name in WHOLE else value})
        except (EngineError, ValueError) as exc:
            self.studio.session.noticed.emit("error", f"{FIELDS[name][0]}: {classify(exc)}")
            self.refresh()

    def refresh(self):
        studio = self.studio
        self.task.fill(studio.tasks(), studio.task)
        kind = studio.kind
        if self.shown is not kind:
            for name in list(self.boxes):
                self.form.removeRow(self.boxes.pop(name))
            for name in [n for n in FIELDS if n in kind.model_fields]:
                label, suffix, decimals, step = FIELDS[name]
                low, high = limits(kind, name)
                if name == "noise" and kind is AuthoredParameters:
                    suffix = " × scale"
                if name == "tolerance" and kind is AuthoredParameters:
                    suffix = " m or rad"
                box = Number(label, low, high, decimals, step, True, suffix)
                box.edited.connect(lambda v, n=name: self.change(n, v))
                self.boxes[name] = box
                self.form.insertRow(self.form.rowCount() - 1, label, box)
            self.shown = kind
        for name, box in self.boxes.items():
            if studio.current is not None:
                box.show_value(getattr(studio.current, name))
        self.about.setText(studio.environment.limits if studio.current is not None else studio.bench.state(studio.task) or "")
        self.lock()

    def lock(self):
        on = self.studio.lab is not None
        self.task.setEnabled(on)
        for w in self.boxes.values():
            w.setEnabled(on and self.studio.current is not None)
