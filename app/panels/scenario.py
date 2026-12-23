"""The Simulate panel: what the model does, for how long, and one button. Everything else is folded away."""

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import QCheckBox, QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ...domain.contracts.asset import Body, Collider, Component, SetComponent
from ...domain.contracts.simulation import HOLD, LOOSE, PUSH
from ...simulation.acting import actions, creature
from ...utils.engine_errors import EngineError
from ..shell import theme
from .fields import Choice, Number, Section, button, note
from .training import scroll

TESTS = {
    "rigid-body": "Pushes every dynamic body once. The seed sets direction and strength.",
    "rig-motion": "Plays the active animation clip. Animated colliders push dynamic bodies.",
    "articulated": "Joints of the rig are physical. Motors follow the active clip or hold the pose, as far as gravity "
                   "and contacts let them. Springy joints that the clip does not move give way and swing back. "
                   "Without motors the joints swing freely.",
}
HELP = {"upright": "Help from outside keeps it upright.",
        "carry": "Help from outside keeps it upright and carries its weight.",
        "none": "It gets no help, so it can fall over."}
SPECIAL = ("body_nested", "run_joints", "run_clip")  # what only a special test refuses
STILL = ("run_still", "run_bodies", "body_shape")


def subject(info):
    """The name of what a run is about: the model that holds the joints, or the one loose body."""
    objects = {o.id: o for o in info.objects}
    joints = [j.object for j in info.rig.joints if j.kind != "fixed" and j.object in objects] if info.rig else []
    moving = joints or [o.id for o in info.objects if o.component and o.component.body and o.component.body.dynamic]

    def line(oid):
        while oid is not None:
            yield oid
            oid = objects[oid].parent

    if not moving:
        return "The scene"
    shared = set.intersection(*(set(line(oid)) for oid in moving))
    found = next((oid for oid in line(moving[0]) if oid in shared and oid not in joints), None)
    if found is None:
        return "The scene" if len(moving) > 1 else objects[moving[0]].name or "The model"
    # A group that holds nothing else is the model itself.
    while (above := objects[found].parent) is not None and sum(o.parent == above for o in info.objects) == 1:
        found = above
    return objects[found].name or "The model"


def remedy(session):
    """What to tell the operator about a run that failed: (text, what a button can do about it, how)."""
    error = session.trouble
    if error.reason in SPECIAL and session.run_settings.scenario != "auto":
        def automatic():
            session.configure_run(scenario="auto")
            session.play_run()

        return ("The chosen test does not fit this scene. The automatic one simulates any scene, "
                "also models with joints.", "Use automatic and run", automatic)
    if error.reason in STILL:
        obj = session.object(session.selection[-1]) if session.selection else None
        if obj is None or session.asset is None or obj.id not in session.asset.buffers:
            return ("Physics moves objects that have a rigid body, or that hang on a joint, and there is none yet. "
                    "Click the object that should fall or move, then use the button that appears here.", None, None)

        def movable():
            base = obj.component or Component()
            body = base.body.model_copy(update={"dynamic": True}) if base.body else Body()
            collider = base.collider if base.collider and base.collider.type != "none" else Collider(type="box")
            session.edit("Make movable", [SetComponent(op="component", id=obj.id, value=base.model_copy(
                update=dict(body=body, collider=collider)))])

        name = obj.name or "the object"
        return (f"Physics moves objects that have a rigid body, or that hang on a joint. "
                f"This gives “{name}” a rigid body, which changes the scene. Undo takes it back.",
                f"Let “{name[:24]}” move", movable)
    if error.reason == "run_length":
        return (f"{error} This scene has too many moving parts to record {session.run_settings.duration:g} s.",
                "Run for 4 s instead", lambda: (session.configure_run(duration=4.0, rate=60), session.play_run()))
    return str(error), None, None


class Card(QFrame):
    """A message over the view, for a run that cannot start. It says why and offers the way out."""

    def __init__(self, session, parent):
        super().__init__(parent, objectName="card")
        self.session = session
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        box = QVBoxLayout(self)
        box.setContentsMargins(20, 16, 20, 16)
        box.setSpacing(10)
        self.title = QLabel("The simulation could not run", objectName="cardTitle")
        self.text = note(name="cardText")
        self.text.setFixedWidth(380)
        self.fix = QPushButton()
        self.fix.setAccessibleName("Solve it")
        self.fix.setObjectName("primary")
        self.fix.clicked.connect(self._fix)
        self.hide_ = QPushButton("Close")
        self.hide_.clicked.connect(session.discard_run)
        box.addWidget(self.title)
        box.addWidget(self.text)
        row = QHBoxLayout()
        row.addWidget(self.fix)
        row.addWidget(self.hide_)
        row.addStretch()
        box.addLayout(row)
        self.work = None

    def _fix(self):
        if self.work is not None:
            self.work()

    def refresh(self, on):
        on = on and self.session.trouble is not None
        if on:
            text, label, self.work = remedy(self.session)
            self.text.setText(text)
            self.fix.setText(label or "")
            self.fix.setAccessibleName(label or "")
            self.fix.setVisible(label is not None)
            self.text.setFixedHeight(self.text.heightForWidth(self.text.width()))
        self.setVisible(on)


class Scenario(QWidget):
    game = Signal()  # the operator wants to see what was trained

    def __init__(self, session):
        super().__init__(objectName="panel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.session = session
        outer = QVBoxLayout(self)
        outer.setContentsMargins(1, 0, 1, 1)
        outer.setSpacing(0)
        inside = QWidget(objectName="panel")
        column = QVBoxLayout(inside)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        box = QVBoxLayout()
        box.setContentsMargins(14, 12, 14, 12)
        box.setSpacing(8)
        self.question = QLabel()
        self.question.setWordWrap(True)
        box.addWidget(self.question)
        self.action = Choice("Action")
        self.action.chosen.connect(lambda v: self.change(action=v))
        box.addWidget(self.action)
        row = QHBoxLayout()
        row.addWidget(QLabel("For"))
        self.duration = Number("Duration", 0.1, 120, 1, 1.0, True, " s")
        self.duration.edited.connect(lambda v: self.change(duration=v))
        row.addWidget(self.duration, 1)
        box.addLayout(row)
        self.support = Choice("Help")
        self.support.setToolTip("A real creature has to balance by itself. This help acts from outside.")
        self.support.chosen.connect(lambda v: self.change(support=v))
        box.addWidget(self.support)
        self.go = QPushButton()
        self.go.setObjectName("primary")
        self.go.setIconSize(QSize(18, 18))
        self.go.setMinimumHeight(36)
        self.go.setToolTip("F5 or Space")
        self.go.clicked.connect(self.press)
        box.addWidget(self.go)
        self.about = note()
        box.addWidget(self.about)
        self.trained = button("play", action=self.game.emit)
        self.trained.setText("Trained tasks")
        self.trained.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        box.addWidget(self.trained)
        column.addLayout(box)
        self.more = Section("More settings")
        self.more.set_open(False)
        column.addWidget(self.more)
        column.addStretch()
        self._settings()
        self.area = scroll(inside)
        outer.addWidget(self.area)
        for signal in (session.playback, session.opened, session.changed, session.studio.bench.changed):
            signal.connect(self.refresh)
        self.refresh()

    def _settings(self):
        more = self.more
        self.kind = Choice("Test")
        self.kind.chosen.connect(lambda v: self.change(scenario=v))
        more.row("Test", self.kind)
        self.motors = Choice("Motors")
        self.motors.chosen.connect(lambda v: self.change(motors=v))
        more.row("Motors", self.motors)
        self.gravity = Number("Gravity", -100, 100, 2, 0.1, True, " m/s²")
        self.gravity.edited.connect(lambda v: self.change(gravity=v))
        more.row("Gravity", self.gravity)
        self.density = Number("Density", 0.1, 30000, 1, 10, True, " kg/m³")
        self.density.setToolTip("How heavy moving parts without a mass of their own are. Water has 1000 kg/m³")
        self.density.edited.connect(lambda v: self.change(density=v))
        more.row("Density", self.density)
        self.grip = QCheckBox("Firm contacts")
        self.grip.setToolTip("Things at rest on a slope or under a load stay where they are, instead of creeping slowly")
        self.grip.clicked.connect(lambda on: self.change(grip=on))
        more.form.addRow("", self.grip)
        self.air = QCheckBox("Air")
        self.air.setToolTip("Moving parts feel the air. Thin parts, such as wings, also get lift")
        self.air.clicked.connect(lambda on: self.change(air=on))
        more.form.addRow("", self.air)
        self.wind = Number("Wind", 0, 60, 1, 0.5, True, " m/s")
        self.wind.edited.connect(lambda v: self.change(wind=v))
        more.row("Wind", self.wind)
        self.wind_angle = Number("Wind direction", -360, 360, 0, 15, True, " °")
        self.wind_angle.setToolTip("Where the wind blows to, from X towards Y")
        self.wind_angle.edited.connect(lambda v: self.change(wind_angle=v))
        more.row("Towards", self.wind_angle)
        self.measures = QCheckBox("Show forces and contacts")
        more.form.addRow("", self.measures)
        self.seed = Number("Seed", 0, 2**31 - 1, 0, 1, True)
        self.seed.setToolTip("Another number gives another push. The same number repeats the run exactly")
        self.seed.edited.connect(lambda v: self.change(seed=int(v)))
        more.row("Seed", self.seed)
        self.rate = Choice("Fixed step")
        self.rate.setToolTip("Shorter steps are more exact and take longer")
        self.rate.chosen.connect(lambda v: self.change(rate=v))
        more.row("Fixed step", self.rate)
        self.after = Choice("Reset behavior")
        self.after.chosen.connect(lambda v: self.change(reset=v))
        more.row("On reset", self.after)

    def change(self, **values):
        """Another choice begins a new run. While one is playing, the new one starts at once."""
        playing = self.session.playing == "run"
        try:
            self.session.configure_run(**values)
        except EngineError as exc:
            self.session.noticed.emit("error", str(exc))
            return
        if playing and self.session.run is None:
            self.session.play_run()

    def title(self):
        """What is simulated, in one or two words."""
        settings = self.session.settled()
        return next((n for n, v in actions(self.session.info) if v == settings.action), "") \
            if settings.scenario == "auto" else settings.scenario

    def press(self):
        session = self.session
        session.pause() if session.playing == "run" else session.play_run()

    def _describe(self, settings, name, helped):
        info = self.session.info
        if settings.scenario != "auto":
            return TESTS[settings.scenario]
        who, action = subject(info), settings.action
        if action == PUSH:
            text = f"{who} gets one push at the start. The seed decides its direction and strength."
        elif action == LOOSE:
            text = "The motors are off. Everything falls as its joints allow."
        elif action == HOLD:
            text = "The motors hold the pose while gravity and contacts act." if info.rig and info.rig.joints \
                else "Only gravity and contacts act."
        else:
            text = f"{who} repeats “{name}” while gravity and contacts act on it."
        return f"{text} {HELP[settings.support]}" if helped else text

    def refresh(self):
        session, chosen = self.session, self.session.run_settings
        info, playing = session.info, session.playing == "run"
        offered = actions(info) if info else []
        settings = session.settled() if info else chosen
        auto = settings.scenario == "auto"
        helped = auto and info is not None and settings.action not in (LOOSE, PUSH) and creature(info) is not None
        self.question.setText(f"What should <b>{escaped(subject(info))}</b> do?" if info else "Open a scene to simulate it.")
        self.action.fill(offered if auto else [("A special test, see More settings", None)], settings.action if auto else None)
        self.support.fill([("Help it balance", "upright"), ("Help it balance and stay up", "carry"),
                           ("No help", "none")], settings.support)
        self.support.setVisible(helped)
        self.duration.show_value(settings.duration)
        name = next((n for n, v in offered if v == settings.action), "")
        self.about.setText(self._describe(settings, name, helped) + " Your scene does not change." if info else "")
        tasks = [d.name for d in session.studio.bench.rows.values() if info and d.document == info.document]
        self.trained.setVisible(bool(tasks))
        self.trained.setToolTip("Play them in Game: " + ", ".join(tasks))
        run = session.run
        if session.building is not None:
            text, icon = "Preparing…", "play"
        elif playing:
            text, icon = "Pause", "pause"
        elif run is None or session.run_tick == 0:
            text, icon = "Run", "play"
        else:
            text, icon = ("Play again", "play") if session.run_tick >= run.total else ("Continue", "play")
        self.go.setText(text)
        self.go.setIcon(theme.icon(icon, theme.ON_ACCENT))
        self.go.setEnabled(session.asset is not None and session.building is None)
        self.kind.fill([("Automatic", "auto"), ("Push loose bodies", "rigid-body"), ("Clip moves the parts", "rig-motion"),
                        ("Clip drives the motors", "articulated")], settings.scenario)
        self.motors.fill([("Follow the clip", "follow"), ("Follow, others springy", "springy"), ("Off", "off")], settings.motors)
        self.gravity.show_value(settings.gravity)
        self.density.show_value(settings.density or 0.0)
        self.grip.setChecked(settings.grip)
        self.air.setChecked(settings.air)
        self.wind.show_value(settings.wind)
        self.wind_angle.show_value(settings.wind_angle)
        self.seed.show_value(settings.seed)
        self.rate.fill([(f"1/{r} s", r) for r in (30, 60, 120, 240)], settings.rate)
        self.after.fill([("Go back to the start", "initial"), ("Go back and run again", "restart")], settings.reset)
        form = self.more.form
        form.setRowVisible(self.motors, settings.scenario == "articulated")
        form.setRowVisible(self.density, auto)
        form.setRowVisible(self.wind, settings.air)
        form.setRowVisible(self.wind_angle, settings.air)
        for w in (self.kind, self.seed, self.gravity, self.density, self.motors, self.grip, self.air, self.wind,
                  self.wind_angle, self.rate, self.after, self.duration, self.support):
            w.setEnabled(info is not None)
        self.action.setEnabled(info is not None and auto)


def escaped(text):
    return text.replace("&", "&amp;").replace("<", "&lt;")
