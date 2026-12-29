"""Training: permission, settings, live curves and saved policy versions."""

from html import escape

from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import (
    QCheckBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from ...domain.contracts.training import Budget, Learner
from ...training.model_registry import REPEATS, compare, measured
from .charts import COLOURS, Lines, Series
from .environment import EnvironmentPanel
from .fields import Choice, Number, Section, note
from .task_form import TaskSection, elastic, fill, limits, table

BUDGET = (("updates", "Updates", 0, 10), ("lanes", "Episodes per update", 0, 1), ("minutes", "Time limit", 1, 5),
          ("evaluate_every", "Evaluate every", 0, 5), ("evaluation_episodes", "Evaluation episodes", 0, 4))
KEEP = 8  # newest versions that a clean-up never deletes
LEARNER = (("seed", "Seed", 0, 1), ("learning_rate", "Learning rate", 3, 0.5), ("gamma", "Discount", 3, 0.01),
           ("entropy", "Exploration bonus", 4, 0.001))


class Column(QScrollArea):
    """Never narrower than its fields, whatever the font. They would be cut off, because it only scrolls up and down."""

    MOST = 420

    def setWidget(self, content):
        super().setWidget(content)
        content.installEventFilter(self)

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.LayoutRequest and watched is self.widget():
            need = watched.minimumSizeHint().width() + self.verticalScrollBar().sizeHint().width()
            self.setMinimumWidth(min(need, self.MOST))
        return super().eventFilter(watched, event)


def scroll(content, column=False):
    out = Column() if column else QScrollArea()
    out.setWidgetResizable(True)
    out.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    out.setWidget(content)
    return out


def percent(evaluation):
    return "–" if evaluation is None else f"{evaluation.success:.0%}"


class TrainingSetup(QWidget):
    def __init__(self, studio):
        super().__init__(objectName="panel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.studio = studio
        outer = QVBoxLayout(self)
        outer.setContentsMargins(1, 0, 1, 1)
        inside = QWidget(objectName="panel")
        box = QVBoxLayout(inside)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        gate = Section("Permission")
        self.allow = QCheckBox("Allow training in this project")
        self.allow.clicked.connect(studio.allow)
        gate.form.addRow(self.allow)
        gate.form.addRow(note("Governance signs every job and can end it. Training runs in simulation only and the "
                              "permission ends when the project closes."))
        box.addWidget(gate)
        box.addWidget(TaskSection(studio))
        self.environment = EnvironmentPanel(studio)
        box.addWidget(self.environment)
        job = Section("Job")
        self.name = QLineEdit("Policy")
        self.name.setMaxLength(80)
        self.name.setAccessibleName("Policy name")
        job.row("Name", self.name)
        self.start_from = Choice("Start from")
        self.start_from.chosen.connect(self._from)
        self.start = None
        job.row("Start from", self.start_from)
        self.boxes = {}
        for part, rows, kind in (("budget", BUDGET, Budget), ("learner", LEARNER, Learner)):
            for name, label, decimals, step in rows:
                low, high = limits(kind, name)
                widget = Number(label, low, high, decimals, step, True, " min" if name == "minutes" else "")
                widget.edited.connect(lambda v, p=part, n=name: self.change(p, n, v))
                self.boxes[part, name] = widget
                job.row(label, widget)
        self.repeats = Number("Repeats", 1, REPEATS, 0, 1, True)
        self.repeats.setToolTip("Train again from the next seeds, to see how much the result depends on luck")
        job.row("Repeats", self.repeats)
        self.job = job
        box.addWidget(job)
        self.why = note()
        self.why.setContentsMargins(14, 8, 10, 8)
        box.addWidget(self.why)
        box.addStretch()
        outer.addWidget(scroll(inside, column=True))
        for signal in (studio.changed, studio.trained, studio.tested, studio.listed, studio.bench.changed):
            signal.connect(self.refresh)
        self.refresh()

    def _from(self, value):
        self.start = value
        self.repeats.setEnabled(value is None)

    def change(self, part, name, value):
        kind = {"budget": Budget, "learner": Learner}[part]
        whole = kind.model_fields[name].annotation is int
        try:
            self.studio.teach(**{part: {name: int(value) if whole else value}})
        except ValueError:
            self.studio.session.noticed.emit("error", "At most 60 evaluations fit in one job. Evaluate less often.")
            self.refresh()

    def refresh(self):
        studio = self.studio
        self.allow.setChecked(studio.allowed)
        busy = studio.lab is not None and studio.lab.busy()
        on = studio.lab is not None and not busy
        self.allow.setEnabled(on)
        self.job.body.setEnabled(on)
        spec = studio.taught
        for (part, name), widget in self.boxes.items():
            widget.show_value(getattr(getattr(spec, part), name))
        items = [("Nothing learned yet", None)]
        for p in studio.usable():
            if p.best:
                items.append((f"{p.name}, best ({p.best.checkpoint.version[:9]})", (p.model, p.best.checkpoint.version)))
            if p.latest is not p.best:
                items.append((f"{p.name}, latest ({p.latest.checkpoint.version[:9]})",
                              (p.model, p.latest.checkpoint.version)))
        if self.start not in [v for _, v in items]:
            self.start = None
        self.start_from.fill(items, self.start)
        self.repeats.setEnabled(self.start is None)
        reason = studio.why_not() or (None if studio.allowed else "Allow training to start a job.")
        self.why.setText(reason or "")
        self.why.setVisible(bool(reason))

    def begin(self):
        repeats = int(self.repeats.value()) if self.start is None else 1
        return self.studio.train(self.name.text().strip() or "Policy", self.start, repeats)


class Learning(QWidget):
    """Curves of the current job, or of the selected policy."""

    def __init__(self, studio):
        super().__init__(objectName="panel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.studio = studio
        box = QVBoxLayout(self)
        box.setContentsMargins(8, 6, 8, 6)
        self.line = elastic(QLabel(objectName="note"))
        self.line.setAccessibleName("Training progress")
        box.addWidget(self.line)
        row = QHBoxLayout()
        empty = "Start a job, or choose a saved policy."
        self.success = Lines("Successful episodes", "Policy step", "%", (0, 1), empty)
        self.reward = Lines("Mean reward", "Policy step", empty=empty)
        row.addWidget(self.success, 1)
        row.addWidget(self.reward, 1)
        box.addLayout(row, 1)
        self.policy = None
        studio.trained.connect(self.refresh)
        studio.changed.connect(self.refresh)
        self.refresh()

    def show_policy(self, policy):
        self.policy = policy
        self.refresh()

    def refresh(self):
        trainer = self.studio.trainer
        if trainer is not None and (trainer.active or self.policy is None or self.policy.model == trainer.model):
            self._job(trainer)
        elif self.policy is not None and self.studio.lab is not None:
            rows = [(v.checkpoint.policy.step, e) for v in self.policy.versions for e in v.evaluations]
            self.line.setText(f"{self.policy.name}: {len(self.policy.versions)} saved versions")
            self._draw((), rows)
        else:
            self.line.setText("")
            self._draw((), ())

    def _job(self, trainer):
        now = trainer.progress
        budget = trainer.spec.budget
        series = self.studio.series
        if series is not None and series.result:
            self.line.setText(series.result)
            self._draw(now.points, now.evaluations)
            return
        parts = [*([f"Run {len(series.models)} of {series.count}"] if series is not None else []), now.state.capitalize(), f"update {len(now.points)} of {budget.updates}",
                 f"{now.decisions:,} decisions executed", f"{now.rejected} rejected", f"{now.seconds:.0f} s"]
        if now.message:
            parts.append(now.message)
        self.line.setText("  ·  ".join(parts))
        self._draw(now.points, now.evaluations)

    def _draw(self, points, evaluations):
        fixed = [(s, e) for s, e in evaluations if e.split == "fixed"]
        judged = dict((s, e) for s, e in sorted(fixed, key=lambda r: r[0]) if e.controller == "policy")
        steps = [*(p.step for p in points), *judged]
        ends = (min(steps), max(steps)) if steps else ()
        for chart, name in ((self.success, "success"), (self.reward, "reward")):
            out = []
            if points:
                out.append(Series("While exploring", COLOURS["policy"], tuple(p.step for p in points),
                                  tuple(getattr(p, name) for p in points), thin=True))
            if judged:
                out.append(Series("Policy", COLOURS["policy"], tuple(judged),
                                  tuple(getattr(e, name) for e in judged.values())))
            for kind in ("reference", "random"):
                found = next((e for _, e in fixed if e.controller == kind), None)
                if found and ends:
                    out.append(Series(kind.capitalize(), COLOURS[kind], ends, (getattr(found, name),) * 2, level=True))
            chart.show_series(out)


class Policies(QWidget):
    """Saved versions with their evidence."""

    def __init__(self, studio, learning):
        super().__init__(objectName="panel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.studio, self.learning = studio, learning
        box = QVBoxLayout(self)
        box.setContentsMargins(10, 10, 10, 10)
        box.setSpacing(8)
        self.which = Choice("Policy")
        self.which.chosen.connect(self._choose)
        self.model = self.task = None
        box.addWidget(self.which)
        self.list = table(["Version", "Fixed", "Held-out", "Reward"], "Policy versions")
        self.list.currentItemChanged.connect(lambda *_: self._details())
        self.list.itemClicked.connect(lambda item: setattr(self, "picked", item.data(0, 0x0100)))
        self.picked = None  # the version the operator chose. Without a choice the best one is shown.
        box.addWidget(self.list, 3)
        row = QHBoxLayout()
        self.watch = QPushButton("Replay")
        self.watch.setToolTip("Let this version act in the first held-out episode")
        self.watch.clicked.connect(self._watch)
        self.back = QPushButton("Roll back")
        self.back.setToolTip("Put this version back into the running job")
        self.back.clicked.connect(self._rollback)
        self.clean = QPushButton("Clean up")
        self.clean.setToolTip(f"Delete older versions. The best one, the {KEEP} newest and all that results refer to stay.")
        self.clean.clicked.connect(self._clean)
        for w in (self.watch, self.back, self.clean):
            row.addWidget(w)
        row.addStretch()
        box.addLayout(row)
        self.details = note()
        self.details.setTextFormat(Qt.TextFormat.RichText)
        box.addWidget(scroll(self.details), 4)
        self.key = None
        studio.listed.connect(self.refresh)
        studio.changed.connect(self.refresh)
        studio.trained.connect(self._buttons)
        self.refresh()

    @property
    def policy(self):
        return next((p for p in self.studio.policies if p.model == self.model), None)

    def _choose(self, model):
        self.model = model
        self.refresh()

    def refresh(self):
        studio = self.studio
        trainer = studio.trainer
        known = [p.model for p in studio.policies]
        if trainer is not None and trainer.active and trainer.model in known:
            self.model = trainer.model
        else:
            fitting = studio.usable()
            if self.task != studio.task and fitting:  # another task was chosen, so show what was learned for it
                self.model = None
            if self.model not in known:
                newest = max(fitting or studio.policies, default=None, key=lambda p: p.latest.checkpoint.created)
                self.model = newest.model if newest else None
            if fitting:
                self.task = studio.task
        self.which.fill([(p.name, p.model) for p in studio.policies], self.model)
        self.which.setEnabled(bool(known))
        policy = self.policy
        key = (self.model, tuple((v.checkpoint.version, len(v.evaluations)) for v in policy.versions)) if policy else None
        if key != self.key:
            self.key = key
            rows = []
            best = policy.best if policy else None
            for v in reversed(policy.versions if policy else ()):
                fixed = measured(v, "policy", "fixed")
                name = v.checkpoint.version[:9] + ("  best" if v is best else "") + (
                    "  with help" if v.conditions and v.conditions.assisted else "")
                rows.append(((name, percent(fixed), percent(measured(v, "policy", "held-out")),
                              f"{fixed.reward:.2f}" if fixed else "–"), v.checkpoint.version))
            fill(self.list, rows)
            versions = [r[1] for r in rows]
            wanted = self.picked if self.picked in versions else best.checkpoint.version if best else None
            if wanted:
                self.list.setCurrentItem(self.list.topLevelItem(versions.index(wanted)))
        self.learning.show_policy(policy)
        self._details()

    @property
    def record(self):
        item = self.list.currentItem()
        return self.studio.version(self.model, item.data(0, 0x0100)) if item else None

    def _buttons(self):
        record, trainer = self.record, self.studio.trainer
        self.watch.setEnabled(record is not None and self.studio.session.link.missing() is None)
        self.back.setEnabled(record is not None and trainer is not None and trainer.active
                             and trainer.model == self.model)
        self.clean.setEnabled(self.policy is not None and len(self.policy.versions) > KEEP and self.studio.allowed
                              and self.studio.why_not() is None)

    def _clean(self):
        box = QMessageBox(self)
        box.setWindowTitle("Clean up")
        box.setText(f"Delete older versions of {self.policy.name}?")
        box.setInformativeText(f"The best version, the {KEEP} newest and every version that an experiment, a round or a "
                               "continued job refers to stay. Deleted versions cannot be restored.")
        go = box.addButton("Delete", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        if box.clickedButton() is go:
            self.studio.prune(self.model, KEEP)

    def _details(self):
        self._buttons()
        v = self.record
        if v is None:
            self.details.setText("Finished and stopped jobs leave their versions here.")
            return
        rows = []
        for e in v.evaluations:
            rows.append(f"<tr><td>{e.controller.capitalize()}</td><td>{e.split}</td><td align=right>{e.success:.0%}</td>"
                        f"<td align=right>{e.reward:.2f}</td><td align=right>{len(e.scores)}</td></tr>")
        best = self.policy.best
        lines = [f"<table cellspacing=6><tr><td>Controller</td><td>Seeds</td><td>Success</td><td>Reward</td>"
                 f"<td>Episodes</td></tr>{''.join(rows)}</table>"]
        if best is not None and best is not v and best.scenario == v.scenario:
            change = compare(best, v).get("fixed")
            if change:
                lines.append(f"Against the best version: {change['success']:+.0%} success, {change['reward']:+.2f} reward.")
        ref = v.checkpoint.policy
        spec = v.spec
        facts = (("Step", ref.step), ("Episodes", ref.episodes), ("Learned decisions", ref.transitions),
                 ("Continued from", v.restored_from or "nothing"), ("Job", {"budget": "finished", "time": "time limit",
                  "user": "stopped"}.get(v.stopped, "running")), ("Seed", spec.learner.seed),
                 ("Learning rate", f"{spec.learner.learning_rate:g}"), ("Policy hash", ref.parameter_hash[:16]),
                 ("Scenario hash", v.scenario[:16]), ("SLAI revision", v.slai[:12]), ("Physics", v.engine),
                 ("Project revision", v.project_revision), ("Created", v.checkpoint.created[:19].replace("T", " ")),
                 ("Help from outside", escape(str(v.conditions or "not recorded"))),
                 ("Training episodes", sum(r.count for r in v.trained) if v.trained is not None else "not recorded"))
        lines.append("<table cellspacing=6>" + "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in facts) + "</table>")
        self.details.setText("".join(lines))

    def _watch(self):
        self.studio.watch(self.model, self.record.checkpoint.version)

    def _rollback(self):
        trainer = self.studio.trainer
        self.studio.guard("Roll back", lambda: trainer.rollback(self.record.checkpoint.version))
