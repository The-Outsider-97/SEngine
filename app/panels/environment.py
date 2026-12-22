"""Edit a user-defined environment: what moves, what counts as success and what the policy senses.

Every input changes one field of the definition. The studio freezes the result with the scene again.
"""

import math

from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLineEdit, QMessageBox, QPushButton, QVBoxLayout, QWidget

from ...domain.contracts.authored import (
    Contacts, Definition, Event, EventsGoal, JointGoal, Motor, Range, ReachGoal, Rewards, Start, Sense, SurviveGoal,
    Thruster, Tilt, Timer, Touch, Zone,
)
from .fields import Choice, Number, Section, Vector, note
from .movement import Movement, Surroundings
from .task_form import fill, limits, table

GOALS = (("Bring a point to a target", "reach"), ("Bring a joint to a value", "joint"), ("Last until the end", "survive"),
         ("Make events happen", "events"))
RULES = {"contact": "Touches something", "range": "Joint leaves a range", "zone": "Object leaves a box",
         "tilt": "Object leans too far"}
SENSES = (("tilt", "Lean"), ("spin", "Turning"), ("velocity", "Speed"), ("contact", "Touch"), ("bearing", "Way to target"))
EVENTS = {"zone": "Object enters a box", "range": "Joint is in a range", "touch": "Two objects touch",
          "time": "Time has passed"}
ENDS = (("The episode goes on", ""), ("The episode is won", "won"), ("The episode is lost", "lost"))
REWARDS = (("progress", "Progress", "For each metre or radian closer to the target"),
           ("success", "Success", "Once, when the goal is reached"), ("failure", "Failure", "Once, when a rule is broken"),
           ("time", "Time", "Cost of each decision, or its pay when the goal is to last"),
           ("effort", "Effort", "Cost of each decision that moves something"))


def ask(parent, title, text):
    return QMessageBox.question(parent, title, text) == QMessageBox.StandardButton.Yes


class EnvironmentPanel(QWidget):
    """Sections for the environment that is chosen in the studio. Hidden for built-in tasks."""

    def __init__(self, studio):
        super().__init__(objectName="panel")
        self.studio, self.bench = studio, studio.bench
        self.joint = self.body = self.rule = self.chosen_event = None  # what the operator is looking at
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        self._manage(box)
        self.parts = QWidget()
        inside = QVBoxLayout(self.parts)
        inside.setContentsMargins(0, 0, 0, 0)
        inside.setSpacing(0)
        for build in (self._goal, self._actions, self._movement, self._events, self._rules, self._sensors, self._rewards, self._start,
                      self._surroundings, self._check):
            section = build()
            section.set_open(build in (self._goal, self._check))  # the rest has working values already
            inside.addWidget(section)
        box.addWidget(self.parts)
        for signal in (studio.changed, studio.bench.changed, studio.trained, studio.tested, studio.session.changed):
            signal.connect(self.refresh)
        self.refresh()

    # ---- What is on show ----

    @property
    def name(self):
        return self.studio.task if self.studio.task in self.bench.rows else None

    @property
    def definition(self) -> Definition | None:
        return self.bench.rows.get(self.studio.task)

    @property
    def scene(self):
        found = self.bench.scenes.get(self.studio.task)
        return found[1] if found else None

    def edit(self, **values):
        if self.name is not None:
            self.bench.edit(self.name, **values)

    def _number(self, section, label, low, high, decimals, step, suffix, work, tip=""):
        out = Number(label, low, high, decimals, step, True, suffix)
        out.edited.connect(work)
        out.setToolTip(tip)
        out.name_label = section.row(label, out)
        return out

    def _field(self, section, label, field, decimals, step, suffix="", tip="", model=Definition):
        """An input for one number of the definition itself."""
        low, high = limits(model, field)
        whole = model.model_fields[field].annotation is int
        return self._number(section, label, low, high, decimals, step, suffix,
                            lambda v: self.edit(**{field: int(v) if whole else v}), tip)

    # ---- Sections ----

    def _manage(self, box):
        section = Section("Environments")
        row = QHBoxLayout()
        row.setSpacing(6)
        self.create = QPushButton("New from scene")
        self.create.setToolTip("Turn the open scene into a task. Motors, limits and a first goal are filled in.")
        self.create.clicked.connect(lambda: self.bench.create(f"{self.studio.session.info.name[:60]} task"))
        self.copy = QPushButton("Duplicate")
        self.copy.clicked.connect(lambda: self.bench.duplicate(self.name))
        self.delete = QPushButton("Remove")
        self.delete.clicked.connect(self._remove)
        section.form.addRow(self.create)
        for w in (self.copy, self.delete):
            row.addWidget(w)
        holder = QWidget()
        holder.setLayout(row)
        row.setContentsMargins(0, 0, 0, 0)
        section.form.addRow(holder)
        self.state = note()
        section.form.addRow(self.state)
        box.addWidget(section)

    def _goal(self):
        s = Section("Goal")
        self.title = QLineEdit()
        self.title.setMaxLength(80)
        self.title.setAccessibleName("Environment name")
        self.title.editingFinished.connect(self._rename)
        s.row("Name", self.title)
        self.goal = Choice("Goal")
        self.goal.chosen.connect(self._goal_kind)
        s.row("Goal", self.goal)
        self.target = Choice("Moving object")
        self.target.chosen.connect(lambda v: self._set_goal(object=v))
        self.point = Vector("Point", decimals=3, step=0.01)
        self.point.edited.connect(lambda i, v: self._set_goal(point=tuple(self.point.exact())))
        self.point.setToolTip("The point of the object that has to arrive, in the frame of the object")
        self.center = Vector("Target box centre", decimals=3, step=0.05)
        self.center.edited.connect(lambda i, v: self._set_goal(center=tuple(self.center.exact())))
        self.half = Vector("Target box half size", low=0, decimals=3, step=0.05)
        self.half.edited.connect(lambda i, v: self._set_goal(half=tuple(self.half.exact())))
        self.reachable = QCheckBox("Only where motors reach")
        self.reachable.clicked.connect(lambda on: self._set_goal(reachable=on))
        self.reach_rows = [s.row("Object", self.target), self.target, s.row("Point (m)", self.point), self.point,
                           s.row("Targets (m)", self.center), self.center, s.row("Half (m)", self.half), self.half]
        s.row("", self.reachable)
        self.clear_ = self._number(s, "Clearance", 0, 100, 3, 0.05, " m", lambda v: self._set_goal(clear=v),
                                   "Smallest distance from the start to a target")
        self.reach_rows += [self.reachable, self.clear_, self.clear_.name_label]
        self.goal_joint = Choice("Goal joint")
        self.goal_joint.chosen.connect(self._goal_joint)
        self.lower = self._number(s, "From", -1000, 1000, 3, 0.05, "", lambda v: self._set_goal(lower=self._raw(self.goal_joint.currentData(), v)))
        self.upper = self._number(s, "To", -1000, 1000, 3, 0.05, "", lambda v: self._set_goal(upper=self._raw(self.goal_joint.currentData(), v)))
        s.form.insertRow(s.form.rowCount() - 2, "Joint", self.goal_joint)
        self.joint_rows = [s.form.labelForField(self.goal_joint), self.goal_joint, self.lower, self.lower.name_label,
                           self.upper, self.upper.name_label]
        self.tolerance = self._field(s, "Tolerance", "tolerance", 3, 0.01, " m", "Largest miss that counts as reached")
        self.dwell = self._field(s, "Stay for", "dwell", 0, 1, " decisions", "Decisions in a row inside the tolerance")
        self.horizon = self._field(s, "At most", "horizon", 0, 5, " decisions")
        return s

    def _actions(self):
        s = Section("Actions")
        self.joints = Choice("Joint")
        self.joints.chosen.connect(lambda v: (setattr(self, "joint", v), self.refresh()))
        s.row("Joint", self.joints)
        self.motor = QCheckBox("The policy drives this joint")
        self.motor.clicked.connect(self._motor)
        s.row("", self.motor)
        self.motor_boxes = {
            "step": self._number(s, "Step", 1e-4, 1000, 3, 0.5, "", lambda v: self._set_motor("step", v),
                                 "How far one action moves the command"),
            "effort": self._number(s, "Strength", 0.001, 1e5, 2, 5, "", lambda v: self._set_motor("effort", v),
                                   "Largest torque or force"),
            "lead": self._number(s, "Lead", 1e-4, 2000, 3, 1, "", lambda v: self._set_motor("lead", v),
                                 "How far the command may run ahead of the joint"),
            "bandwidth": self._number(s, "Speed", 1, 60, 1, 1, " rad/s", lambda v: self._set_motor("bandwidth", v),
                                      "How fast the joint follows its command"),
        }
        self.clip = Choice("Other joints")
        self.clip.setToolTip("What joints without a motor do. The policy does not sense them unless you observe them.")
        self.clip.chosen.connect(lambda v: self.edit(clip=v))
        s.row("Other joints", self.clip)
        self.bodies = Choice("Body")
        self.bodies.chosen.connect(lambda v: (setattr(self, "body", v), self.refresh()))
        self.body_label = s.row("Body", self.bodies)
        self.push = QCheckBox("The policy pushes this body")
        self.push.clicked.connect(self._push)
        s.row("", self.push)
        self.force = self._number(s, "Force", 0.001, 10000, 2, 1, " N", lambda v: self._set_push(force=v))
        axes = QWidget()
        row = QHBoxLayout(axes)
        row.setContentsMargins(0, 0, 0, 0)
        self.axes = {}
        for a in "xyz":
            self.axes[a] = item = QCheckBox(a.upper())
            item.setAccessibleName(f"Push along {a.upper()}")
            item.clicked.connect(self._axes)
            row.addWidget(item)
        row.addStretch()
        self.axes_label = s.row("Along", axes)
        turns = QWidget()
        row = QHBoxLayout(turns)
        row.setContentsMargins(0, 0, 0, 0)
        self.turns = {}
        for a in "xyz":
            self.turns[a] = item = QCheckBox(a.upper())
            item.setAccessibleName(f"Turn about {a.upper()}")
            item.clicked.connect(self._turning)
            row.addWidget(item)
        row.addStretch()
        self.turns_label = s.row("Turns", turns)
        self.torque = self._number(s, "Torque", 0.001, 10000, 3, 0.5, " N m", lambda v: self._set_push(torque=v))
        self.own = QCheckBox("In its own axes")
        self.own.setToolTip("Forward stays forward for the body when it turns")
        self.own.clicked.connect(lambda on: self._set_push(own=on))
        s.row("", self.own)
        self.push_rows = [self.force, self.force.name_label, axes, self.axes_label, turns, self.turns_label, self.own]
        self.torque_rows = [self.torque, self.torque.name_label]
        self.rate = Choice("Physics rate")
        self.rate.chosen.connect(lambda v: self.edit(rate=v))
        s.row("Physics", self.rate)
        self.ticks = self._field(s, "Decide every", "decision_ticks", 0, 1, " ticks")
        self.pace = note()
        s.form.addRow(self.pace)
        return s

    def _movement(self):
        self.movement = Movement(self)
        return self.movement

    def _surroundings(self):
        self.surroundings = Surroundings(self)
        return self.surroundings

    def _events(self):
        s = Section("Events")
        self.events = table(["Event", "After", "Ends"], "Events")
        self.events.setFixedHeight(112)
        self.events.currentItemChanged.connect(lambda *_: self._event_chosen())
        s.form.addRow(self.events)
        self.add_event = Choice("Add event")
        self.add_event.chosen.connect(self._add_event)
        self.drop_event = QPushButton("Remove")
        self.drop_event.setAccessibleName("Remove event")
        self.drop_event.clicked.connect(self._drop_event)
        row = QWidget()
        line = QHBoxLayout(row)
        line.setContentsMargins(0, 0, 0, 0)
        line.addWidget(self.add_event, 1)
        line.addWidget(self.drop_event)
        s.form.addRow(row)
        self.event_name = QLineEdit()
        self.event_name.setMaxLength(40)
        self.event_name.setAccessibleName("Event name")
        self.event_name.editingFinished.connect(self._rename_event)
        self.event_object = Choice("Event object")
        self.event_object.chosen.connect(lambda v: self._set_when(**{
            "joint" if self._shown_event().when.kind == "range" else "object": v}))
        self.event_other = Choice("Touches")
        self.event_other.chosen.connect(lambda v: self._set_when(other=v))
        self.event_center = Vector("Event box centre", decimals=3, step=0.05)
        self.event_center.edited.connect(lambda i, v: self._set_when(center=tuple(self.event_center.exact())))
        self.event_half = Vector("Event box half size", low=0, decimals=3, step=0.05)
        self.event_half.edited.connect(lambda i, v: self._set_when(half=tuple(self.event_half.exact())))
        self.event_rows = {"name": [s.row("Name", self.event_name), self.event_name],
                           "object": [s.row("Object", self.event_object), self.event_object],
                           "touch": [s.row("Touches", self.event_other), self.event_other],
                           "zone": [s.row("Centre (m)", self.event_center), self.event_center,
                                    s.row("Half (m)", self.event_half), self.event_half]}
        self.event_low = self._number(s, "Lowest", -1000, 1000, 3, 0.05, "", lambda v: self._set_when(lower=v))
        self.event_high = self._number(s, "Highest", -1000, 1000, 3, 0.05, "", lambda v: self._set_when(upper=v))
        self.event_time = self._number(s, "Seconds", 0, 400, 2, 0.5, " s", lambda v: self._set_when(seconds=v))
        self.event_rows["range"] = [self.event_low, self.event_low.name_label, self.event_high, self.event_high.name_label]
        self.event_rows["time"] = [self.event_time, self.event_time.name_label]
        self.event_after = Choice("Only after")
        self.event_after.chosen.connect(lambda v: self._set_event(after=v))
        self.event_ends = Choice("What it does")
        self.event_ends.chosen.connect(lambda v: self._set_event(ends=v))
        self.event_reward = Number("Event reward", *limits(Event, "reward"), 3, 0.1, True)
        self.event_reward.edited.connect(lambda v: self._set_event(reward=v))
        for text, w in (("Only after", self.event_after), ("Then", self.event_ends), ("Reward", self.event_reward)):
            self.event_rows["name"] += [s.row(text, w), w]
        return s

    def _rules(self):
        s = Section("Failure rules")
        self.rules = table(["Fails when", "Object"], "Failure rules", 1)
        self.rules.setFixedHeight(96)
        self.rules.currentItemChanged.connect(lambda *_: self._rule_chosen())
        s.form.addRow(self.rules)
        self.add_rule = Choice("Add rule")
        self.add_rule.chosen.connect(self._add_rule)
        self.drop_rule = QPushButton("Remove")
        self.drop_rule.clicked.connect(self._drop_rule)
        row = QWidget()
        line = QHBoxLayout(row)
        line.setContentsMargins(0, 0, 0, 0)
        line.addWidget(self.add_rule, 1)
        line.addWidget(self.drop_rule)
        s.form.addRow(row)
        self.rule_object = Choice("Rule object")
        self.rule_object.chosen.connect(self._rule_object)
        self.rule_label = s.row("Object", self.rule_object)
        self.rule_low = self._number(s, "Lowest", -1000, 1000, 3, 0.05, "", lambda v: self._set_rule(lower=v))
        self.rule_high = self._number(s, "Highest", -1000, 1000, 3, 0.05, "", lambda v: self._set_rule(upper=v))
        self.rule_center = Vector("Zone centre", decimals=3, step=0.05)
        self.rule_center.edited.connect(lambda i, v: self._set_rule(center=tuple(self.rule_center.exact())))
        self.rule_half = Vector("Zone half size", low=0, decimals=3, step=0.05)
        self.rule_half.edited.connect(lambda i, v: self._set_rule(half=tuple(self.rule_half.exact())))
        self.zone_rows = [s.row("Centre (m)", self.rule_center), self.rule_center, s.row("Half (m)", self.rule_half),
                          self.rule_half]
        self.rule_tilt = self._number(s, "Leans over", 0.5, 177, 1, 5, " °", lambda v: self._set_rule(limit=math.radians(v)))
        self.tilt_rows = [self.rule_tilt, self.rule_tilt.name_label]
        self.range_rows = [self.rule_low, self.rule_low.name_label, self.rule_high, self.rule_high.name_label]
        return s

    def _sensors(self):
        s = Section("Observations")
        self.watched = Choice("Also observe")
        self.watched.chosen.connect(self._watch)
        s.row("Add joint", self.watched)
        self.clearance = QCheckBox("Free height below the point")
        self.clearance.clicked.connect(lambda on: self.edit(clearance=on))
        s.form.addRow("", self.clearance)
        self.sensing = None
        self.sensed = Choice("Object to sense")
        self.sensed.chosen.connect(lambda v: (setattr(self, "sensing", v), self.refresh()))
        s.row("Object", self.sensed)
        self.senses = {}
        for start in (0, 3):
            holder = QWidget()
            row = QHBoxLayout(holder)
            row.setContentsMargins(0, 0, 0, 0)
            for kind, text in SENSES[start:start + 3]:
                self.senses[kind] = item = QCheckBox(text)
                item.clicked.connect(lambda on, k=kind: self._sense(k, on))
                row.addWidget(item)
            row.addStretch()
            s.row("Senses" if not start else "", holder)
        self.terms = table(["Sensor", "Unit", "Full scale"], "Observations")
        self.terms.setFixedHeight(150)
        s.form.addRow(self.terms)
        return s

    def _rewards(self):
        s = Section("Reward")
        self.weights = {}
        for name, label, tip in REWARDS:
            self.weights[name] = self._number(s, label, 0, 5, 3, 0.1 if name in ("progress", "success", "failure") else 0.005,
                                              "", lambda v, n=name: self._weigh(n, v), tip)
        return s

    def _start(self):
        s = Section("Start and physics")
        self.start_joints = self._number(
            s, "Joint start", 0, 100, 1, 5, " %", lambda v: self._set_start(joints=v / 100),
            "How far every joint may start away from its pose in the scene, as a part of the way to its limits")
        self.offset = Vector("Random shift", low=0, high=1000, decimals=3, step=0.05)
        self.offset.setToolTip("Largest random shift of every free body at the start")
        self.offset.edited.connect(lambda i, v: self._set_start(offset=tuple(self.offset.exact())))
        self.offset_label = s.row("Shift (m)", self.offset)
        self.gravity = self._field(s, "Gravity", "gravity", 2, 0.1, " m/s²")
        self.damping = self._field(s, "Damping", "damping", 3, 0.1, "", "N m s/rad for a hinge, N s/m for a slider")
        self.density = self._field(s, "Density", "density", 0, 50, " kg/m³", "Of moving solids without a mass of their own")
        return s

    def _check(self):
        s = Section("Check")
        self.try_ = QPushButton("Try 20 episodes")
        self.try_.setToolTip("Plays fixed episodes with a rule-based controller and at random. "
                             "A good task is one that rules can solve and chance cannot.")
        self.try_.clicked.connect(lambda: self.bench.check(self.name))
        s.form.addRow(self.try_)
        self.tried = table(["Controller", "Success", "Reward"], "Check results")
        self.tried.setFixedHeight(84)
        s.form.addRow(self.tried)
        self.notes = note()
        s.form.addRow(self.notes)
        return s

    # ---- Units: angles are shown in degrees ----

    def _part(self, oid):
        i = self.scene.joint(oid) if self.scene is not None and oid is not None else None
        return self.scene.parts[i] if i is not None else None

    def _turns(self, oid):
        part = self._part(oid)
        return part is not None and part.kind == "hinge"

    def _shown(self, oid, value):
        return math.degrees(value) if self._turns(oid) else value

    def _raw(self, oid, value):
        """The stored value. A value typed at a limit may not pass it by a rounding error."""
        part = self._part(oid)
        value = math.radians(value) if self._turns(oid) else value
        if part is not None:
            for edge in (part.lower, part.upper):
                if abs(value - edge) < 1e-4:
                    return edge
        return value

    def _unit(self, box, oid, turning=" °", sliding=" m"):
        box._quiet = True
        box.setSuffix(turning if self._turns(oid) else sliding)
        box._quiet = False

    # ---- Changes ----

    def _rename(self):
        text = self.title.text().strip()
        if self.definition is not None and text and text != self.definition.name:
            self.edit(name=text)

    def _remove(self):
        if ask(self, "Remove environment", f"Remove {self.definition.name}? Policies and results that use it stay."):
            self.bench.remove(self.name)

    def _joints(self):
        return [(m.name, m.object) for m in self.scene.mounts if self.scene.joint(m.object) is not None] if self.scene else []

    def _moving(self):
        return [(m.name, m.object) for m in self.scene.mounts if m.part is not None] if self.scene else []

    def _line(self, oid):
        """The part that carries an object, and every part above it."""
        part = self.scene.mount(oid).part
        while part is not None:
            yield part
            part = self.scene.parts[part].parent

    def _pushable(self):
        """Free bodies and what joints carry, each once."""
        if not self.scene:
            return []
        out, seen = [], set()
        for m in self.scene.mounts:
            solid = self.scene.pushed(m.object) if m.part is not None else None
            if solid is not None and self.scene.parts[solid].object == m.object and solid not in seen:
                seen.add(solid)
                out.append((m.name, m.object))
        return out

    def _free(self):
        """Free bodies first, then everything else that moves."""
        rows = self._moving()
        return sorted(rows, key=lambda r: self.scene.parts[self.scene.mount(r[1]).part].kind != "free")

    def _solid(self):
        return [(m.name, m.object) for m in self.scene.mounts if self.scene.solids(m.object)] if self.scene else []

    def _goal_kind(self, kind):
        d = self.definition
        if kind == d.goal.kind:
            return
        if kind == "events":
            if any(e.ends == "won" for e in d.events):
                self.edit(goal=EventsGoal())
                return
            made = self._new_event("zone", "Finish") or self._new_event("range", "Finish")
            if made is None or len(d.events) >= 8:
                self.studio.session.noticed.emit("warning", "Let one of the events win the episode first.")
                self.refresh()
                return
            self.edit(goal=EventsGoal(), events=(*d.events, made.model_copy(update={"ends": "won"})))
        elif kind == "survive":
            if not d.rules:
                joints = self._joints()
                if not joints:
                    self.studio.session.noticed.emit("warning", "Add a failure rule first. Without one, every episode would last.")
                    self.refresh()
                    return
                part = self._part(joints[0][1])
                edge = 0.05 * (part.upper - part.lower)
                self.edit(goal=SurviveGoal(), rules=(Range(joint=part.object, lower=part.lower + edge, upper=part.upper - edge),))
                return
            self.edit(goal=SurviveGoal())
        elif kind == "joint":
            joints = self._joints()
            if not joints:
                self.studio.session.noticed.emit("warning", "This scene has no joint that moves something solid.")
                self.refresh()
                return
            self.edit(goal=self._joint_goal(next((m.joint for m in d.motors), joints[0][1])))
        else:
            moving = self._moving()
            driven = {i for i in (self.scene.joint(m.joint) for m in d.motors)}
            held = [o for _, o in moving if driven & set(self._line(o))]
            oid = held[-1] if held else d.thrusters[0].body if d.thrusters else moving[-1][1]
            at = self.bench.place(self.name, oid)
            self.edit(goal=ReachGoal(object=oid, center=at, half=(0.5, 0.5, 0.5 if held else 0.0), reachable=bool(held),
                                     clear=0.1))

    def _joint_goal(self, oid):
        part = self._part(oid)
        edge = 0.1 * (part.upper - part.lower)
        return JointGoal(joint=oid, lower=part.lower + edge, upper=part.upper - edge)

    def _goal_joint(self, oid):
        self.edit(goal=self._joint_goal(oid))

    def _update(self, record, **values):
        """A changed copy. Invalid values are reported by the workbench, which checks the whole definition."""
        return {**record.__dict__, **values}

    def _set_goal(self, **values):
        self.edit(goal=self._update(self.definition.goal, **values))

    def _motor(self, on):
        d, oid = self.definition, self.joint
        if on:
            part = self._part(oid)
            step = min(0.1, (part.upper - part.lower) / 30)
            self.edit(passive=tuple(p for p in d.passive if p.joint != oid), motors=(*d.motors, Motor(joint=oid, step=step, lead=5 * step, effort=self.bench.load_of(self.name, oid))))
        else:
            self.edit(motors=tuple(m for m in d.motors if m.joint != oid))
        self.refresh()

    def _set_motor(self, field, value):
        if field in ("step", "lead") and self._turns(self.joint):
            value = math.radians(value)
        self.edit(motors=tuple(self._update(m, **{field: value}) if m.joint == self.joint else m
                               for m in self.definition.motors))

    def _push(self, on):
        d = self.definition
        if on:
            part = self.scene.parts[self.scene.pushed(self.body)]
            self.edit(thrusters=(*d.thrusters, Thruster(body=self.body, force=min(1e4, max(0.01, round(10 * part.mass, 2))))))
        else:
            self.edit(thrusters=tuple(t for t in d.thrusters if t.body != self.body))
        self.refresh()

    def _set_push(self, **values):
        self.edit(thrusters=tuple(self._update(t, **values) if t.body == self.body else t for t in self.definition.thrusters))

    def _axes(self):
        chosen = tuple(a for a, w in self.axes.items() if w.isChecked())
        if chosen or any(w.isChecked() for w in self.turns.values()):
            self._set_push(axes=chosen)
        else:  # no axis means no push
            self._push(False)

    def _turning(self):
        chosen = tuple(a for a, w in self.turns.items() if w.isChecked())
        now = next(t for t in self.definition.thrusters if t.body == self.body)
        if chosen or now.axes:
            size = max(self.scene.parts[self.scene.pushed(self.body)].half)
            self._set_push(turns=chosen, torque=(now.torque or min(1e4, max(0.001, round(now.force * size, 3)))) if chosen else 0.0)
            self.refresh()
        else:
            self._push(False)

    def _sense(self, kind, on):
        d, oid = self.definition, self.sensing
        rest = tuple(x for x in d.senses if (x.object, x.kind) != (oid, kind))
        self.edit(senses=(*rest, Sense(object=oid, kind=kind)) if on else rest)
        self.refresh()

    def _rule_chosen(self):
        item = self.rules.currentItem()
        self.rule = item.data(0, 0x0100) if item else None
        self._show_rule()

    def _add_rule(self, kind):
        d = self.definition
        if kind == "contact":
            solid = self._solid()
            made = Contacts(objects=(next((m.joint for m in d.motors), solid[0][1]),)) if solid else None
        elif kind == "range":
            joints = self._joints()
            part = self._part(joints[0][1]) if joints else None
            made = Range(joint=part.object, lower=part.lower, upper=part.upper) if part else None
        elif kind == "tilt":
            free = self._free()
            made = Tilt(object=free[0][1], limit=0.8) if free else None
        else:
            moving = self._moving()
            made = Zone(object=moving[-1][1], center=self.bench.place(self.name, moving[-1][1]), half=(1.0, 1.0, 1.0)) \
                if moving else None
        if made is None:
            self.studio.session.noticed.emit("warning", "This scene has nothing that such a rule could watch.")
            return
        if self.bench.edit(self.name, rules=(*d.rules, made)):
            self.rules.setCurrentItem(self.rules.topLevelItem(len(d.rules)))

    def _drop_rule(self):
        self.edit(rules=tuple(r for i, r in enumerate(self.definition.rules) if i != self.rule))

    def _set_rule(self, **values):
        rule = self.definition.rules[self.rule]
        if rule.kind == "range":
            values = {k: self._raw(rule.joint, v) if k in ("lower", "upper") else v for k, v in values.items()}
        self.edit(rules=tuple(self._update(r, **values) if i == self.rule else r
                              for i, r in enumerate(self.definition.rules)))

    def _rule_object(self, oid):
        kind = self.definition.rules[self.rule].kind
        if kind == "contact":
            self._set_rule(objects=(oid,))
        elif kind == "range":
            part = self._part(oid)
            rules = list(self.definition.rules)
            rules[self.rule] = Range(joint=oid, lower=part.lower, upper=part.upper)
            self.edit(rules=tuple(rules))
        elif kind == "tilt":
            self._set_rule(object=oid)
        else:
            self._set_rule(object=oid, center=self.bench.place(self.name, oid))

    def _shown_event(self):
        events = self.definition.events if self.definition is not None else ()
        return events[self.chosen_event] if self.chosen_event is not None and self.chosen_event < len(events) else None

    def _event_chosen(self):
        item = self.events.currentItem()
        self.chosen_event = item.data(0, 0x0100) if item else None
        self._show_event()

    def _held(self):
        """Objects that the motors carry, else those that are pushed, else everything that moves."""
        d, moving = self.definition, self._moving()
        driven = {self.scene.joint(m.joint) for m in d.motors} - {None}
        return [o for _, o in moving if driven & set(self._line(o))] or [t.body for t in d.thrusters] or [o for _, o in moving]

    def _new_event(self, kind, name):
        joints, held, solid = self._joints(), self._held(), self._solid()
        if kind == "zone" and held:
            when = Zone(object=held[-1], center=self.bench.place(self.name, held[-1]), half=(0.2, 0.2, 0.2))
        elif kind == "range" and joints:
            part = self._part(joints[0][1])
            when = Range(joint=part.object, lower=part.lower, upper=(part.lower + part.upper) / 2)
        elif kind == "touch":
            one = next((o for o in reversed(held) if self.scene.solids(o)), None)
            two = next((o for _, o in solid if one is not None and not set(self.scene.solids(o)) & set(self.scene.solids(one))), None)
            if two is None:
                return None
            when = Touch(object=one, other=two)
        elif kind == "time":
            when = Timer(seconds=1.0)
        else:
            return None
        return Event(name=name, when=when)

    def _add_event(self, kind):
        d = self.definition
        made = self._new_event(kind, f"Event {len(d.events) + 1}")
        if made is None:
            self.studio.session.noticed.emit("warning", "This scene has nothing that such an event could watch.")
            self.refresh()
        elif self.bench.edit(self.name, events=(*d.events, made)):
            self.events.setCurrentItem(self.events.topLevelItem(len(d.events)))

    def _drop_event(self):
        """Later events that waited for this one then wait for what it waited for."""
        d, gone = self.definition, self.chosen_event
        after = d.events[gone].after
        left = []
        for i, e in enumerate(d.events):
            if i != gone:
                wait = after if e.after == gone else e.after
                left.append(e.model_copy(update={"after": wait - 1 if wait is not None and wait > gone else wait}))
        self.edit(events=tuple(left))

    def _set_event(self, **values):
        self.edit(events=tuple(self._update(e, **values) if i == self.chosen_event else e
                               for i, e in enumerate(self.definition.events)))

    def _set_when(self, **values):
        when = self._shown_event().when
        if "joint" in values:
            part = self._part(values["joint"])
            values = dict(joint=part.object, lower=part.lower, upper=(part.lower + part.upper) / 2)
        elif when.kind == "range":
            values = {k: self._raw(when.joint, v) for k, v in values.items()}
        elif when.kind == "zone" and "object" in values:
            values["center"] = self.bench.place(self.name, values["object"])
        self._set_event(when=self._update(when, **values))

    def _rename_event(self):
        event, text = self._shown_event(), self.event_name.text().strip()
        if event is not None and text and text != event.name:
            self._set_event(name=text)

    def _watch(self, oid):
        watch = self.definition.watch
        self.edit(watch=tuple(w for w in watch if w != oid) if oid in watch else (*watch, oid))

    def _weigh(self, name, value):
        self.edit(rewards=Rewards.model_validate({**self.definition.rewards.model_dump(), name: value}))

    def _set_start(self, **values):
        self.edit(start=Start.model_validate({**self.definition.start.model_dump(), **values}))

    # ---- Display ----

    def refresh(self):
        studio, d, scene = self.studio, self.definition, self.scene
        open_ = studio.lab is not None
        busy = open_ and studio.lab.busy()
        self.create.setEnabled(open_ and studio.session.asset is not None)
        self.copy.setEnabled(d is not None)
        self.delete.setEnabled(d is not None and not busy)
        problem = self.bench.state(self.name) if d is not None else None
        if d is None:
            text = "Built-in tasks are fixed. Make a task of your own from the open scene." if open_ else "Open a project first."
        else:
            text = problem or "Ready. It uses the scene as it is now."
        self.state.setText(text)
        self.parts.setVisible(d is not None)
        self.parts.setEnabled(d is not None and scene is not None and not busy)
        if d is None or scene is None:
            return
        names = {m.object: m.name for m in scene.mounts}
        self._show_goal(d)
        self._show_actions(d)
        self.events.blockSignals(True)
        fill(self.events, [((e.name, d.events[e.after].name if e.after is not None else "–", e.ends or "–"), i)
                           for i, e in enumerate(d.events)])
        self.chosen_event = min(self.chosen_event or 0, len(d.events) - 1) if d.events else None
        if self.chosen_event is not None:
            self.events.setCurrentItem(self.events.topLevelItem(self.chosen_event))
        self.events.blockSignals(False)
        self.add_event.fill([("Add an event…", None), *((t, k) for k, t in EVENTS.items())], None)
        self.add_event.setCurrentIndex(0)
        self.add_event.setEnabled(len(d.events) < 8)
        self._show_event()
        fill_rules = [((RULES[r.kind], ", ".join(names.get(o, "not in the scene") for o in (
            r.objects if r.kind == "contact" else (r.joint if r.kind == "range" else r.object,)))), i)
            for i, r in enumerate(d.rules)]
        now = self.rule
        self.rules.blockSignals(True)
        fill(self.rules, fill_rules)
        self.rule = min(now or 0, len(d.rules) - 1) if d.rules else None
        if self.rule is not None:
            self.rules.setCurrentItem(self.rules.topLevelItem(self.rule))
        self.rules.blockSignals(False)
        self.add_rule.fill([("Add a rule…", None), *((t, k) for k, t in RULES.items())], None)
        self.add_rule.setCurrentIndex(0)
        self._show_rule()
        sensed = {m.joint for m in d.motors}
        self.watched.fill([("Choose a joint…", None), *(
            (f"{n} (observed)" if o in d.watch else n, o) for n, o in self._joints() if o not in sensed)], None)
        self.watched.setCurrentIndex(0)
        self.clearance.setChecked(d.clearance)
        self.clearance.setEnabled(d.goal.kind == "reach")
        moving = self._free()
        if self.sensing not in [o for _, o in moving]:
            self.sensing = next((x.object for x in d.senses), moving[0][1] if moving else None)
        self.sensed.fill([(f"{n} (sensed)" if any(x.object == o for x in d.senses) else n, o) for n, o in moving], self.sensing)
        for kind, w in self.senses.items():
            w.setChecked(any((x.object, x.kind) == (self.sensing, kind) for x in d.senses))
            w.setEnabled(self.sensing is not None and (kind != "contact" or bool(scene.solids(self.sensing))))
        environment = studio.environment
        fill(self.terms, [((t.name.replace(".", " "), t.unit, f"{t.scale:.3g}"), None) for t in environment.observation]
             if environment else [])
        for name, w in self.weights.items():
            w.show_value(getattr(d.rewards, name))
        self.start_joints.show_value(100 * d.start.joints)
        self.offset.show_value(d.start.offset)
        free = any(p.kind == "free" for p in scene.parts)
        for w in (self.offset, self.offset_label):
            w.setVisible(free)
        for w, field in ((self.gravity, "gravity"), (self.damping, "damping"), (self.density, "density")):
            w.show_value(getattr(d, field))
        self.surroundings.display(d)
        self._show_check(problem)

    def _show_goal(self, d):
        goal = d.goal
        if not self.title.hasFocus():
            self.title.setText(d.name)
        self.goal.fill(GOALS, goal.kind)
        for w in self.reach_rows:
            w.setVisible(goal.kind == "reach")
        for w in self.joint_rows:
            w.setVisible(goal.kind == "joint")
        unit = " m"
        if goal.kind == "reach":
            self.target.fill(self._moving(), goal.object)
            self.point.show_value(goal.point)
            self.center.show_value(goal.center)
            self.half.show_value(goal.half)
            self.reachable.setChecked(goal.reachable)
            self.reachable.setEnabled(bool(d.motors))
            self.clear_.show_value(goal.clear)
        elif goal.kind == "joint":
            self.goal_joint.fill(self._joints(), goal.joint)
            for w, value in ((self.lower, goal.lower), (self.upper, goal.upper)):
                self._unit(w, goal.joint)
                w.show_value(self._shown(goal.joint, value))
            unit = " rad" if self._turns(goal.joint) else " m"
        for w in (self.tolerance, self.tolerance.name_label, self.dwell, self.dwell.name_label):
            w.setVisible(goal.kind in ("reach", "joint"))
        self.tolerance._quiet = True
        self.tolerance.setSuffix(unit)
        self.tolerance._quiet = False
        self.tolerance.show_value(d.tolerance)
        self.dwell.show_value(d.dwell)
        self.horizon.show_value(d.horizon)

    def _show_actions(self, d):
        joints, driven = self._joints(), {m.joint: m for m in d.motors}
        known = [o for _, o in joints]
        if self.joint not in known:
            self.joint = next((o for o in known if o in driven), known[0] if known else None)
        self.joints.fill([(f"{n} (driven)" if o in driven else n, o) for n, o in joints], self.joint)
        self.joints.setEnabled(bool(joints))
        self.motor.setEnabled(bool(joints))
        motor = driven.get(self.joint)
        self.motor.setChecked(motor is not None)
        self._unit(self.motor_boxes["step"], self.joint)
        self._unit(self.motor_boxes["lead"], self.joint)
        self._unit(self.motor_boxes["effort"], self.joint, " N m", " N")
        for name, w in self.motor_boxes.items():
            w.setVisible(motor is not None)
            w.name_label.setVisible(motor is not None)
            if motor is not None:
                value = getattr(motor, name)
                w.show_value(self._shown(self.joint, value) if name in ("step", "lead") else value)
        info = self.studio.session.info
        clips = info.rig.clips if info is not None and info.document == d.document and info.rig else ()
        rows = [("Swing freely", None), *((f"Repeat {c.name}", c.id) for c in clips)]
        if d.clip not in [v for _, v in rows]:
            rows.append(("Clip that is not in the scene", d.clip))
        self.clip.fill(rows, d.clip)
        self.movement.display(d, clips)
        self.clip.setEnabled(len(rows) > 1)
        bodies, pushed = self._pushable(), {t.body: t for t in d.thrusters}
        known = [o for _, o in bodies]
        if self.body not in known:
            self.body = next((o for o in known if o in pushed), known[0] if known else None)
        self.bodies.fill([(f"{n} (pushed)" if o in pushed else n, o) for n, o in bodies], self.body)
        for w in (self.bodies, self.push):
            w.setEnabled(bool(bodies))
        thruster = pushed.get(self.body)
        self.push.setChecked(thruster is not None)
        for w in self.push_rows:
            w.setVisible(thruster is not None)
        if thruster is not None:
            self.force.show_value(thruster.force)
            for a, w in self.axes.items():
                w.setChecked(a in thruster.axes)
            for a, w in self.turns.items():
                w.setChecked(a in thruster.turns)
            self.own.setChecked(thruster.own)
            self.torque.show_value(thruster.torque)
        for w in self.torque_rows:
            w.setVisible(thruster is not None and bool(thruster.turns))
        self.rate.fill([(f"{r} ticks per second", r) for r in (30, 60, 120, 240)], d.rate)
        self.ticks.show_value(d.decision_ticks)
        self.pace.setText(f"{d.actions} actions, {d.rate / d.decision_ticks:.3g} decisions per second, "
                          f"at most {d.horizon * d.decision_ticks / d.rate:.3g} s for an episode.")

    def _show_event(self):
        event = self._shown_event()
        kind = event.when.kind if event else None
        self.drop_event.setEnabled(event is not None)
        for name, widgets in self.event_rows.items():
            for w in widgets:
                w.setVisible(event is not None and (name in ("name", kind) or name == "object" and kind != "time"))
        if event is None:
            return
        when, d = event.when, self.definition
        if not self.event_name.hasFocus():
            self.event_name.setText(event.name)
        if kind == "zone":
            self.event_object.fill(self._moving(), when.object)
            self.event_center.show_value(when.center)
            self.event_half.show_value(when.half)
        elif kind == "touch":
            self.event_object.fill([r for r in self._moving() if self.scene.solids(r[1])], when.object)
            self.event_other.fill(self._solid(), when.other)
        elif kind == "range":
            self.event_object.fill(self._joints(), when.joint)
            for w, value in ((self.event_low, when.lower), (self.event_high, when.upper)):
                self._unit(w, when.joint)
                w.show_value(self._shown(when.joint, value))
        else:
            self.event_time.show_value(when.seconds)
        self.event_after.fill([("Nothing", None), *((e.name, i) for i, e in enumerate(d.events[:self.chosen_event]))], event.after)
        self.event_ends.fill(ENDS, event.ends)
        self.event_reward.show_value(event.reward)

    def _show_rule(self):
        d = self.definition
        rule = d.rules[self.rule] if d is not None and self.rule is not None and self.rule < len(d.rules) else None
        kind = rule.kind if rule else None
        self.drop_rule.setEnabled(rule is not None)
        for w in (self.rule_object, self.rule_label):
            w.setVisible(rule is not None)
        for w in self.range_rows:
            w.setVisible(kind == "range")
        for w in self.zone_rows:
            w.setVisible(kind == "zone")
        for w in self.tilt_rows:
            w.setVisible(kind == "tilt")
        if kind == "contact":
            many = len(rule.objects) > 1
            self.rule_object.fill(([("Several objects", None)] if many else []) + self._solid(),
                                  None if many else rule.objects[0])
        elif kind == "range":
            self.rule_object.fill(self._joints(), rule.joint)
            for w, value in ((self.rule_low, rule.lower), (self.rule_high, rule.upper)):
                self._unit(w, rule.joint)
                w.show_value(self._shown(rule.joint, value))
        elif kind == "tilt":
            self.rule_object.fill(self._free(), rule.object)
            self.rule_tilt.show_value(math.degrees(rule.limit))
        elif kind == "zone":
            self.rule_object.fill(self._moving(), rule.object)
            self.rule_center.show_value(rule.center)
            self.rule_half.show_value(rule.half)

    def _show_check(self, problem):
        now = self.studio.current
        found = self.bench.checks.get(now.environment) if now is not None and now.task == "authored" else None
        if found is not None and found[0] != now:
            found = None  # measured under other physics
        self.try_.setEnabled(problem is None and self.bench.checking is None)
        self.try_.setText("Trying…" if self.bench.checking is not None else "Try 20 episodes")
        fill(self.tried, [((e.controller.capitalize(), f"{e.success:.0%}", f"{e.reward:.2f}"), None)
                          for e in found[1]] if found else [])
        lines = list(self.scene.notes)
        if found:
            good, luck = (e.success for e in found[1])
            if luck > 0.5:
                lines.insert(0, "Chance alone often succeeds. Move the targets away from the start or lower the tolerance.")
            elif good < 0.5:
                lines.insert(0, "The rule-based controller often fails. The task may be out of reach, or it may need planning.")
        self.notes.setText("\n".join(lines))
        self.notes.setVisible(bool(lines))
