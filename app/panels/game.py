"""Play a task: who acts, with which keys, and what the round measured."""

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget

from ...domain.contracts.behavior import Binding, Bindings
from ...games.game_project import standard
from ...domain.contracts.environment import task_key
from ...simulation.tasks import task_type
from ..shell.studio import SPEEDS
from .charts import NAMES
from .fields import Choice, Number, Section, note
from .task_form import TaskSection, fill, table
from .training import scroll

UNITS = {"distance": "m", "nearest": "m", "grip.x": "m", "grip.z": "m", "ball.x": "m", "ball.z": "m", "target.x": "m",
         "ball.vx": "m/s", "ball.vz": "m/s"}


def unit_of(name, environment):
    """Unit of a measured value. A user-defined environment names the units of its sensors itself."""
    if environment.origin is None:
        return UNITS.get(name, "rad" if name.endswith("angle") else "N m" if name.endswith("effort") else "")
    sensed = {t.name: t.unit for t in environment.observation}
    if name in ("distance", "nearest", "target"):
        return sensed.get("target.error", "m" if "target.distance" in sensed else "")
    return sensed.get(name, "m" if name.startswith(("point.", "target.")) else "")


class KeyBox(QLineEdit):
    """Press a key to bind it. Backspace removes the binding."""

    def __init__(self, action, changed):
        super().__init__()
        self.changed = changed
        self.setReadOnly(True)
        self.setAccessibleName(f"Keys for {action}")
        self.setPlaceholderText("Press a key")

    def event(self, event):
        if event.type() == QEvent.Type.ShortcutOverride:
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab, Qt.Key.Key_Escape):
            event.ignore()
            return
        if event.key() in (Qt.Key.Key_Backspace, Qt.Key.Key_Delete):
            self.changed(None)
            return
        if event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier == Qt.KeyboardModifier.NoModifier:
            self.changed(QKeySequence(event.key()).toString())


class RoundSetup(QWidget):
    def __init__(self, studio):
        super().__init__(objectName="panel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.studio = studio
        self.driver_, self.chosen, self.speeds = "player", None, dict(SPEEDS)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(1, 0, 1, 1)
        inside = QWidget(objectName="panel")
        box = QVBoxLayout(inside)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        box.addWidget(TaskSection(studio))
        game = Section("Round")
        self.driver = Choice("Who plays")
        self.driver.chosen.connect(self._driver)
        game.row("Who plays", self.driver)
        self.seed = Number("Seed", 0, 2**31 - 1, 0, 1, True)
        self.seed.show_value(1)
        self.seed.setToolTip("The seed decides the start and the target")
        game.row("Seed", self.seed)
        self.speed = Choice("Speed")
        self.speed.chosen.connect(lambda v: self.speeds.__setitem__(studio.task, v))
        game.row("Speed", self.speed)
        box.addWidget(game)
        self.keys = Section("Keys")
        self.boxes, self.shown = {}, None
        self.reset = QPushButton("Standard keys")
        self.reset.clicked.connect(lambda: studio.bind(standard(task_key(studio.current))))
        self.keys.form.addRow("", self.reset)
        box.addWidget(self.keys)
        self.why = note()
        self.why.setContentsMargins(14, 8, 10, 8)
        box.addWidget(self.why)
        box.addStretch()
        outer.addWidget(scroll(inside, column=True))
        for signal in (studio.changed, studio.listed, studio.played, studio.bench.changed):
            signal.connect(self.refresh)
        self.refresh()

    def _driver(self, value):
        self.driver_, self.chosen = value
        self.refresh()

    def _bind(self, action, key):
        """One key per action here. A key that moves leaves its old action."""
        studio = self.studio
        rest = [b for b in studio.bindings().keys if b.action != action and b.key != key]
        new = [Binding(key=key, action=action)] if key else []
        if rest or new:
            studio.bind(Bindings(task=task_key(studio.current), keys=tuple(rest + new)))

    def _changed(self, action, key):
        def work():
            self._bind(action, key)
            return True

        self.studio.guard("Keys", work)
        self.refresh()

    def refresh(self):
        studio = self.studio
        on = studio.lab is not None
        items = [("You", ("player", None)), ("Reference controller", ("reference", None))]
        items += [(f"{p.name} (best version)", ("policy", (p.model, p.best.checkpoint.version)))
                  for p in studio.usable() if p.best]
        if (self.driver_, self.chosen) not in [v for _, v in items]:
            self.driver_, self.chosen = "player", None
        self.driver.fill(items, (self.driver_, self.chosen))
        self.speed.fill([("Real time", 1.0), ("1/2", 0.5), ("1/4", 0.25), ("1/10", 0.1)], self.speeds.get(studio.task, 1.0))
        for w in (self.driver, self.seed, self.speed):
            w.setEnabled(on)
        actions = studio.environment.actions if studio.environment else ()
        if self.shown != actions:
            for box in self.boxes.values():
                self.keys.form.removeRow(box)
            self.boxes = {}
            for i, action in enumerate(actions):
                box = KeyBox(action.label, lambda key, a=action.name: self._changed(a, key))
                self.boxes[action.name] = box
                self.keys.form.insertRow(i, action.label, box)
            self.shown = actions
        found = studio.bindings()
        for name, box in self.boxes.items():
            box.setEnabled(found is not None)
            box.setText(", ".join(b.key for b in found.keys if b.action == name) if found else "")
        self.reset.setEnabled(on and found is not None)
        missing = studio.session.link.missing()
        needs = missing and self.driver_ == "policy"
        reason = studio.unplayable() or (f"A policy needs the SLAI worker. {missing}" if needs else "")
        self.why.setText(reason)
        self.why.setVisible(bool(reason))

    def play_yourself(self):
        self.driver_, self.chosen = "player", None
        self.refresh()

    def begin(self):
        return self.studio.start_round(int(self.seed.value()), self.driver_, self.chosen, self.speeds.get(self.studio.task, 1.0))


class Scorecard(QWidget):
    """Live measurements and the Simulation Agent's proposal."""

    def __init__(self, studio):
        super().__init__(objectName="panel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.studio = studio
        box = QVBoxLayout(self)
        box.setContentsMargins(10, 10, 10, 10)
        box.setSpacing(8)
        self.values = table(["Measured now", "Value"], "Round measurements")
        box.addWidget(self.values, 4)
        self.head = QLabel("Proposal")
        self.head.setStyleSheet("font-weight: 600;")
        box.addWidget(self.head)
        self.text = note()
        box.addWidget(self.text)
        self.ranking = table(["Action", "Outcome", "Reward"], "Predicted actions")
        box.addWidget(self.ranking, 3)
        studio.played.connect(self.refresh)
        self.advice = None
        self.refresh()

    def refresh(self):
        now = self.studio.round
        view = now.view if now else None
        rows = []
        if view:
            rows = [("Decisions", f"{view.decisions} of {now.parameters.horizon}"), ("Reward", f"{view.reward:.3f}")]
            rows += [(f"  {k}", f"{v:.3f}") for k, v in view.totals.items()]
            events = task_type(now.parameters).plan.definition.events if now.parameters.task == "authored" else ()
            rows += [(e.name, "yes" if view.measures[f"event.{i + 1}"] else "no") for i, e in enumerate(events)]
            for k, v in view.measures.items():
                if k.startswith("event."):
                    continue
                rows.append((k.replace(".", " ").capitalize(), f"{v:.3f} {unit_of(k, now.environment)}"))
            counts = view.counts
            rows += [("Actions executed", counts.get("executed", 0)), ("Actions refused", counts.get("rejected", 0)),
                     ("Proposals accepted", view.advised)]
        fill(self.values, [(r, None) for r in rows])
        advice = now.advice if now else None
        if advice is None:
            fill(self.ranking, [])
            if now and now.state == "thinking":
                text = "The Simulation Agent tries every legal action from this exact state."
            elif now and now.message:
                text = now.message
            else:
                text = "Ask during a round. The Simulation Agent tries every legal action on copies of this world and " \
                       "ranks the results. Nothing moves until you accept."
            self.text.setText(text)
        elif advice is not self.advice:
            labels = [a.label for a in now.environment.actions]
            order = sorted(advice.predictions, key=lambda x: (x[1].success, x[1].reward), reverse=True)
            self.text.setText(f"Best: {labels[advice.action]}. {advice.origin}. "
                              "The proposal expires as soon as the world moves.")
            fill(self.ranking, [((labels[a], s.outcome.replace("-", " "), f"{s.reward:.3f}"), a) for a, s in order])
        self.advice = advice


class Rounds(QWidget):
    """Finished rounds of the project. Every row can be replayed exactly."""

    def __init__(self, studio):
        super().__init__(objectName="panel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.studio = studio
        box = QVBoxLayout(self)
        box.setContentsMargins(8, 6, 8, 6)
        row = QHBoxLayout()
        self.best = QLabel(objectName="note")
        row.addWidget(self.best, 1)
        self.again = QPushButton("Replay")
        self.again.clicked.connect(self._replay)
        row.addWidget(self.again)
        box.addLayout(row)
        self.list = table(["Task", "Seed", "Played by", "Result", "Decisions", "Reward", "Proposals"], "Finished rounds")
        self.list.currentItemChanged.connect(lambda *_: self.again.setEnabled(self.list.currentItem() is not None))
        self.list.itemDoubleClicked.connect(lambda *_: self._replay())
        box.addWidget(self.list, 1)
        studio.listed.connect(self.refresh)
        studio.changed.connect(self.refresh)
        self.refresh()

    def refresh(self):
        rounds = self.studio.rounds or ()
        fill(self.list, [((self.studio.title(r.parameters), r.score.seed, NAMES.get(r.driver, "You"), r.ended.replace("-", " "),
                           r.score.decisions, f"{r.score.reward:.3f}", r.advised), i)
                         for i, r in reversed(list(enumerate(rounds)))])
        now = self.studio.current
        best = self.studio.best_round(task_key(now)) if self.studio.best_round and now is not None else None
        self.best.setText(f"Fastest success in this task: {best.score.decisions} decisions, "
                          f"{NAMES.get(best.driver, 'you').lower()}, seed {best.score.seed}" if best
                          else f"Finished rounds: {len(rounds)}" if rounds else "No finished rounds yet.")
        self.again.setEnabled(self.list.currentItem() is not None)

    def _replay(self):
        item = self.list.currentItem()
        if item is not None:
            self.studio.end_round()
            self.studio.show_round(self.studio.rounds[item.data(0, 0x0100)])
