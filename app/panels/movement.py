"""How a model moves by itself in a task: moves made from clips, legs, springs, balance, and the air around it.

Both sections belong to the environment panel, which knows the definition and the scene.
"""

from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QPushButton, QWidget

from ...domain.contracts.authored import Air, Balance, Move, Passive
from .fields import Choice, Section, Vector
from .task_form import fill, table

ROLES = (("Follows the clip", ""), ("Carries the body", "loaded"), ("Hangs on a spring", "passive"))
GRAVITY = 9.81


class Movement(Section):
    def __init__(self, panel):
        super().__init__("Walking and flying")
        self.panel = panel
        self.chosen = self.joint = self.carrier = None  # what the operator is looking at
        self.moves = table(["Action", "Clip", "Speed"], "Moves", 1)
        self.moves.setFixedHeight(96)
        self.moves.currentItemChanged.connect(lambda *_: self._chosen())
        self.form.addRow(self.moves)
        self.add = Choice("Add move")
        self.add.setToolTip("An action that plays a clip on the joints without a motor, such as one step of a walk")
        self.add.chosen.connect(self._add)
        self.drop = QPushButton("Remove")
        self.drop.setAccessibleName("Remove move")
        self.drop.clicked.connect(self._drop)
        row = QWidget()
        line = QHBoxLayout(row)
        line.setContentsMargins(0, 0, 0, 0)
        line.addWidget(self.add, 1)
        line.addWidget(self.drop)
        self.form.addRow(row)
        self.speed = panel._number(self, "Speed", -10, 10, 2, 0.1, " ×", self._speed, "Below zero the clip plays backwards")
        self.fade = panel._number(self, "Fade", 0, 5, 2, 0.05, " s", lambda v: self._set_move(blend=v),
                                  "How long the change to and from this move takes")
        self.joints = Choice("Joint without a motor")
        self.joints.chosen.connect(lambda v: (setattr(self, "joint", v), panel.refresh()))
        self.row("Joint", self.joints)
        self.role = Choice("What the joint does")
        self.role.chosen.connect(self._role)
        self.row("Does", self.role)
        self.stiffness = panel._number(self, "Spring", 0, 1e6, 3, 0.1, "", lambda v: self._spring(stiffness=v),
                                       "N m/rad for a hinge, N/m for a slider. Without a spring it swings freely")
        self.slowing = panel._number(self, "Damping", 0, 1e5, 4, 0.01, "", lambda v: self._spring(damping=v),
                                     "N m s/rad for a hinge, N s/m for a slider")
        self.slowing.setAccessibleName("Spring damping")
        self.bodies = Choice("Free body")
        self.bodies.chosen.connect(lambda v: (setattr(self, "carrier", v), panel.refresh()))
        self.body_label = self.row("Body", self.bodies)
        self.upright = QCheckBox("Keeps itself upright")
        self.upright.setToolTip("A torque from outside, as from a gyroscope or beating wings. It is not free in nature")
        self.upright.clicked.connect(self._upright)
        self.form.addRow("", self.upright)
        self.torque = panel._number(self, "Up to", 0.001, 10000, 3, 0.5, " N m", lambda v: self._balance(torque=v))
        self.torque.setAccessibleName("Balance torque")
        self.quick = panel._number(self, "Quickness", 0.5, 30, 1, 1, " rad/s", lambda v: self._balance(bandwidth=v))
        self.quick.setToolTip("How fast it comes upright. A small creature topples faster and needs more")
        self.heading = QCheckBox("Also keeps its direction")
        self.heading.clicked.connect(lambda on: self._balance(heading=on))
        self.form.addRow("", self.heading)
        self.carried = QCheckBox("Lift carries its weight")
        self.carried.setToolTip("A force along its own up axis, as large as its weight and no larger")
        self.carried.clicked.connect(self._carried)
        self.form.addRow("", self.carried)
        self.lift = panel._number(self, "Lift up to", 0.001, 10000, 2, 1, " N", lambda v: self._balance(lift=v))

    # ---- Changes ----

    @property
    def definition(self):
        return self.panel.definition

    def _chosen(self):
        item = self.moves.currentItem()
        self.chosen = item.data(0, 0x0100) if item else None
        self._show_move()

    def _add(self, clip):
        d = self.definition
        if clip is None:
            return
        used, base = {m.name.lower() for m in d.moves}, self.names[clip][:36]
        name = next(n for n in (base, *(f"{base} {k}" for k in range(2, 20))) if n.lower() not in used)
        if self.panel.bench.edit(self.panel.name, moves=(*d.moves, Move(name=name, clip=clip))):
            self.moves.setCurrentItem(self.moves.topLevelItem(len(d.moves)))
        else:
            self.panel.refresh()

    def _drop(self):
        self.panel.edit(moves=tuple(m for i, m in enumerate(self.definition.moves) if i != self.chosen))
        self.panel.refresh()

    def _set_move(self, **values):
        self.panel.edit(moves=tuple(self.panel._update(m, **values) if i == self.chosen else m
                                    for i, m in enumerate(self.definition.moves)))

    def _speed(self, value):
        if value:
            self._set_move(speed=value)

    def _role(self, role):
        d, oid = self.definition, self.joint
        loaded = tuple(o for o in d.loaded if o != oid) + ((oid,) if role == "loaded" else ())
        passive = tuple(p for p in d.passive if p.joint != oid) + ((Passive(joint=oid),) if role == "passive" else ())
        self.panel.edit(loaded=loaded, passive=passive)
        self.panel.refresh()

    def _spring(self, **values):
        self.panel.edit(passive=tuple(self.panel._update(p, **values) if p.joint == self.joint else p
                                      for p in self.definition.passive))

    def _weight(self):
        """Mass of everything that hangs on the chosen body."""
        scene = self.panel.scene
        body = scene.pushed(self.carrier)

        def on(i):
            while i is not None:
                if i == body:
                    return True
                i = scene.parts[i].parent
            return False

        return sum(p.mass for i, p in enumerate(scene.parts) if on(i))

    def _balance(self, **values):
        """Change the balance of the body, make it, or drop it when nothing is left of it."""
        d = self.definition
        old = next((b for b in d.balance if b.body == self.carrier), None) or Balance(body=self.carrier)
        new = self.panel._update(old, **values)
        rest = tuple(b for b in d.balance if b.body != self.carrier)
        self.panel.edit(balance=(*rest, new) if new["torque"] or new["lift"] else rest)
        self.panel.refresh()

    def _upright(self, on):
        weight = GRAVITY * self._weight()
        size = max(self.panel.scene.parts[self.panel.scene.pushed(self.carrier)].half)
        self._balance(torque=min(1e4, max(0.01, round(weight * size, 3))) if on else 0.0, heading=False,
                      bandwidth=16.0)

    def _carried(self, on):
        self._balance(lift=min(1e4, max(0.01, round(1.5 * GRAVITY * self._weight(), 2))) if on else 0.0)

    # ---- Display ----

    def display(self, d, clips):
        self.names = {c.id: c.name for c in clips}
        self.moves.blockSignals(True)
        fill(self.moves, [((m.name, self.names.get(m.clip, "not in the scene"), f"{m.speed:g} ×"), i)
                          for i, m in enumerate(d.moves)])
        self.chosen = min(self.chosen or 0, len(d.moves) - 1) if d.moves else None
        if self.chosen is not None:
            self.moves.setCurrentItem(self.moves.topLevelItem(self.chosen))
        self.moves.blockSignals(False)
        self.add.fill([("Add a move…", None), *((c.name, c.id) for c in clips)], None)
        self.add.setCurrentIndex(0)
        self.add.setEnabled(bool(clips) and len(d.moves) < 8)
        self._show_move()
        driven = {m.joint for m in d.motors}
        joints = [(n, o) for n, o in self.panel._joints() if o not in driven or o in d.loaded]
        if self.joint not in [o for _, o in joints]:
            self.joint = joints[0][1] if joints else None
        self.joints.fill(joints, self.joint)
        passive = next((p for p in d.passive if p.joint == self.joint), None)
        roles = ROLES if self.joint not in driven else (("Follows its motor", ""), ROLES[1])
        self.role.fill(roles, "loaded" if self.joint in d.loaded else "passive" if passive else "")
        for w in (self.joints, self.role):
            w.setEnabled(bool(joints))
        for w, value in ((self.stiffness, passive and passive.stiffness), (self.slowing, passive and passive.damping)):
            for part in (w, w.name_label):
                part.setVisible(passive is not None)
            if passive is not None:
                w.show_value(value)
        scene = self.panel.scene
        free = [(n, o) for n, o in self.panel._pushable() if scene.parts[scene.pushed(o)].kind == "free"]
        if self.carrier not in [o for _, o in free]:
            self.carrier = next((b.body for b in d.balance), free[0][1] if free else None)
        self.bodies.fill(free, self.carrier)
        balance = next((b for b in d.balance if b.body == self.carrier), None)
        for w in (self.bodies, self.body_label, self.upright, self.carried):
            w.setVisible(bool(free))
        self.upright.setChecked(bool(balance and balance.torque))
        self.carried.setChecked(bool(balance and balance.lift))
        for w in (self.torque, self.torque.name_label, self.quick, self.quick.name_label, self.heading):
            w.setVisible(bool(balance and balance.torque))
        for w in (self.lift, self.lift.name_label):
            w.setVisible(bool(balance and balance.lift))
        if balance:
            self.torque.show_value(balance.torque)
            self.quick.show_value(balance.bandwidth)
            self.heading.setChecked(balance.heading)
            self.lift.show_value(balance.lift)

    def _show_move(self):
        d = self.definition
        move = d.moves[self.chosen] if d is not None and self.chosen is not None and self.chosen < len(d.moves) else None
        self.drop.setEnabled(move is not None)
        for w, value in ((self.speed, move and move.speed), (self.fade, move and move.blend)):
            for part in (w, w.name_label):
                part.setVisible(move is not None)
            if move is not None:
                w.show_value(value)


class Surroundings(Section):
    def __init__(self, panel):
        super().__init__("Contacts and air")
        self.panel = panel
        self.grip = QCheckBox("Firm contacts")
        self.grip.setToolTip("Feet and things at rest on a slope stay where they are, instead of creeping slowly")
        self.grip.clicked.connect(lambda on: panel.edit(grip=on))
        self.form.addRow("", self.grip)
        self.air = QCheckBox("Air")
        self.air.clicked.connect(self._air)
        self.form.addRow("", self.air)
        self.density = panel._number(self, "Density", 0.001, 2000, 3, 0.1, " kg/m³", lambda v: self._set(density=v),
                                     "1.2 for air, 1000 for water")
        self.density.setAccessibleName("Air density")
        self.wind = Vector("Wind", low=-100, high=100, decimals=2, step=0.5)
        self.wind.edited.connect(lambda i, v: self._set(wind=tuple(self.wind.exact())))
        self.wind_label = self.row("Wind (m/s)", self.wind)
        self.wings = Choice("Wing")
        self.wings.setToolTip("Choose an object to make it a wing, or a wing to make it an ordinary solid again")
        self.wings.chosen.connect(self._wing)
        self.wings_label = self.row("Wings", self.wings)
        self.gain = panel._number(self, "Wing force", 0.01, 100, 2, 0.5, " ×", lambda v: self._set(gain=v),
                                  "One is real air. Small models need more to fly like the ones in films")

    def _air(self, on):
        self.panel.edit(air=Air() if on else None)
        self.panel.refresh()

    def _set(self, **values):
        self.panel.edit(air=self.panel._update(self.panel.definition.air, **values))

    def _wing(self, oid):
        if oid is None:
            return
        wings = self.panel.definition.air.wings
        self._set(wings=tuple(o for o in wings if o != oid) if oid in wings else (*wings, oid))
        self.panel.refresh()

    def display(self, d):
        self.grip.setChecked(d.grip)
        self.air.setChecked(d.air is not None)
        for w in (self.density, self.density.name_label, self.wind, self.wind_label, self.wings, self.wings_label,
                  self.gain, self.gain.name_label):
            w.setVisible(d.air is not None)
        if d.air is None:
            return
        scene = self.panel.scene
        able = [(n, o) for n, o in self.panel._solid() if all(
            scene.parts[i].mass and scene.parts[i].shape != "sphere" for i in scene.solids(o))]
        count = len(d.air.wings)
        self.wings.fill([(f"{count} chosen" if count else "Choose…", None), *(
            (f"{n} (wing)" if o in d.air.wings else n, o) for n, o in able)], None)
        self.density.show_value(d.air.density)
        self.wind.show_value(d.air.wind)
        self.gain.show_value(d.air.gain)
