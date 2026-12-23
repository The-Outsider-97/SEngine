"""Scenario settings of the physics preview."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFormLayout, QVBoxLayout, QWidget

from ...utils.engine_errors import EngineError
from .fields import Choice, Number, note

ABOUT = {
    "rigid-body": "Pushes every dynamic body once. The seed sets direction and strength.",
    "rig-motion": "Plays the active animation clip. Animated colliders push dynamic bodies.",
    "articulated": "Joints of the rig are physical. Motors follow the active clip or hold the pose, as far as gravity "
                   "and contacts let them. Without motors the joints swing freely.",
}


class Scenario(QWidget):
    def __init__(self, session):
        super().__init__(objectName="panel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.session = session
        box = QVBoxLayout(self)
        box.setContentsMargins(14, 14, 14, 10)
        box.setSpacing(14)
        self.kind = Choice("Scenario")
        self.kind.chosen.connect(lambda v: self.change(scenario=v))
        box.addWidget(self.kind)
        form = QFormLayout()
        form.setHorizontalSpacing(24)
        form.setVerticalSpacing(12)
        self.seed = Number("Seed", 0, 2**31 - 1, 0, 1, True)
        self.seed.edited.connect(lambda v: self.change(seed=int(v)))
        self.gravity = Number("Gravity", -100, 100, 2, 0.1, True, " m/s²")
        self.gravity.edited.connect(lambda v: self.change(gravity=v))
        form.addRow("Seed", self.seed)
        form.addRow("Gravity", self.gravity)
        self.motors = Choice("Motors")
        self.motors.chosen.connect(lambda v: self.change(motors=v))
        form.addRow("Motors", self.motors)
        self.form = form
        box.addLayout(form)
        self.about = note()
        box.addWidget(self.about)
        box.addStretch()
        for signal in (session.playback, session.opened, session.changed):
            signal.connect(self.refresh)
        self.refresh()

    def change(self, **values):
        try:
            self.session.configure_run(**values)
        except EngineError as exc:
            self.session.noticed.emit("error", str(exc))

    def refresh(self):
        settings = self.session.run_settings
        self.kind.fill([("Rigid-body test", "rigid-body"), ("Rig motion", "rig-motion"),
                        ("Physical joints", "articulated")], settings.scenario)
        self.seed.show_value(settings.seed)
        self.gravity.show_value(settings.gravity)
        self.motors.fill([("Follow the clip", "follow"), ("Off", "off")], settings.motors)
        self.form.setRowVisible(self.motors, settings.scenario == "articulated")
        self.about.setText(ABOUT[settings.scenario])
        for w in (self.kind, self.seed, self.gravity, self.motors):
            w.setEnabled(self.session.info is not None and self.session.playing != "run")
