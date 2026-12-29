"""Experiments: one question, common episodes and the measured answer."""

from html import escape

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QBoxLayout, QCheckBox, QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget

from ...domain.contracts.experiment import TUNABLE, Axis, ExperimentSpec, PolicyVersion
from ...utils.engine_errors import EngineError
from .charts import COLOURS, NAMES, Dots, Lines, Series
from .fields import Choice, Number, Section, note
from .task_form import FIELDS, TaskSection, elastic, fact, fill, limits, table
from .training import scroll

KINDS = {"compare": ("Compare controllers", "Runs every controller in the same episodes."),
         "sweep": ("Sweep one parameter", "Repeats the same episodes for each value."),
         "sensitivity": ("Sensitivity", "Changes one parameter at a time and measures what the reward does."),
         "random": ("Random starts", "SLAI's Simulation Agent draws the starting states itself.")}


class ExperimentSetup(QWidget):
    def __init__(self, studio):
        super().__init__(objectName="panel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.studio = studio
        self.kind_ = "compare"
        self.values = {}  # what the operator typed for each axis
        outer = QVBoxLayout(self)
        outer.setContentsMargins(1, 0, 1, 1)
        inside = QWidget(objectName="panel")
        box = QVBoxLayout(inside)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        box.addWidget(TaskSection(studio))
        self.section = Section("Experiment")
        row = self.section.row
        self.name = QLineEdit("Experiment")
        self.name.setMaxLength(80)
        self.name.setAccessibleName("Experiment name")
        row("Name", self.name)
        self.kind = Choice("Kind")
        self.kind.fill([(t, k) for k, (t, _) in KINDS.items()], self.kind_)
        self.kind.chosen.connect(self._kind)
        row("Kind", self.kind)
        self.about = note()
        self.section.form.addRow(self.about)
        self.axis = Choice("Parameter")
        self.axis.chosen.connect(lambda _: self._axis())
        self.axis_label = row("Parameter", self.axis)
        self.list = QLineEdit()
        self.list.setAccessibleName("Values")
        self.list.setToolTip("Numbers separated by commas")
        self.list.textEdited.connect(lambda t: self.values.__setitem__((studio.task, self.axis.currentData()), t))
        self.list_label = row("Values", self.list)
        self.controllers = {}
        for name in ("policy", "reference", "random"):
            item = QCheckBox(NAMES[name])
            item.setChecked(name != "policy")
            item.clicked.connect(self.refresh)
            self.controllers[name] = item
            row("Controllers" if name == "policy" else "", item)
        self.policy = Choice("Policy version")
        self.policy.chosen.connect(lambda v: setattr(self, "picked", v))
        self.picked = self.chosen = None
        row("Version", self.policy)
        self.episodes = Number("Episodes", 2, 200, 0, 10, True)
        self.episodes.show_value(20)
        row("Episodes", self.episodes)
        self.seed = Number("Seed", 0, 2**31 - 1, 0, 1, True)
        self.seed.show_value(1)
        row("Seed", self.seed)
        box.addWidget(self.section)
        self.why = note()
        self.why.setContentsMargins(14, 8, 10, 8)
        box.addWidget(self.why)
        box.addStretch()
        outer.addWidget(scroll(inside, column=True))
        for signal in (studio.changed, studio.trained, studio.tested, studio.listed, studio.bench.changed):
            signal.connect(self.refresh)
        self.refresh()

    def _kind(self, kind):
        self.kind_ = kind
        self.refresh()

    def _axis(self):
        """Offer values around the present one until the operator types others."""
        studio, name = self.studio, self.axis.currentData()
        text = self.values.get((studio.task, name))
        if text is None:
            low, high = limits(studio.kind, name)
            base = getattr(studio.current, name, None) or high / 4
            text = ", ".join(f"{min(high, max(low, base * f)):.4g}" for f in (0.5, 0.75, 1, 1.5, 2))
            text = ", ".join(dict.fromkeys(text.split(", ")))
        self.list.setText(text)

    def refresh(self):
        studio = self.studio
        busy = studio.lab is not None and studio.lab.busy()
        self.section.body.setEnabled(studio.lab is not None and not busy)
        self.kind.fill([(t, k) for k, (t, _) in KINDS.items()], self.kind_)
        self.about.setText(KINDS[self.kind_][1])
        sweep = self.kind_ == "sweep"
        names = TUNABLE[studio.kind.model_fields["task"].default]
        now = self.axis.currentData()
        self.axis.fill([(FIELDS[n][0], n) for n in names], now if now in names else names[0])
        if now not in names or not self.list.text():
            self._axis()
        for w in (self.axis, self.axis_label, self.list, self.list_label):
            w.setVisible(sweep)
        versions = []
        for p in studio.usable():
            for v in reversed(p.versions):
                ref = PolicyVersion(model=p.model, version=v.checkpoint.version,
                                    parameter_hash=v.checkpoint.policy.parameter_hash)
                versions.append((f"{p.name} {v.checkpoint.version[:9]}{' (best)' if v is p.best else ''}", ref, v is p.best))
        best = next((v for _, v, b in versions if b), versions[0][1] if versions else None)
        self.chosen = self.picked if self.picked in [v for _, v, _ in versions] else best
        self.policy.fill([(t, v) for t, v, _ in versions], self.chosen)
        can = bool(versions) and self.kind_ != "random"
        self.controllers["policy"].setEnabled(can)
        self.controllers["policy"].setToolTip(
            "" if can else "Random starts are drawn without a policy." if versions else "Train a policy for this task first.")
        if not can:
            self.controllers["policy"].setChecked(False)
        self.policy.setEnabled(can and self.controllers["policy"].isChecked())
        reason = studio.why_not()
        self.why.setText(reason or "")
        self.why.setVisible(bool(reason))

    def spec(self):
        chosen = tuple(n for n, w in self.controllers.items() if w.isChecked())
        axis = None
        if self.kind_ == "sweep":
            try:
                values = tuple(float(v) for v in self.list.text().replace(";", ",").split(",") if v.strip())
            except ValueError as exc:
                raise EngineError("validation") from exc
            axis = Axis(name=self.axis.currentData(), values=values)
        return ExperimentSpec(kind=self.kind_, parameters=self.studio.current, controllers=chosen,
                              policy=self.chosen if "policy" in chosen else None, axis=axis,
                              seed=int(self.seed.value()), episodes=int(self.episodes.value()))

    def begin(self):
        spec = self.studio.guard("Experiment", self.spec)
        if spec is not None:
            return self.studio.experiment(spec, self.name.text().strip() or "Experiment")
        return None


class Results(QWidget):
    """Success and reward of every group, as charts and as a table."""

    def __init__(self, studio):
        super().__init__(objectName="panel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.studio = studio
        self.experiment = None
        box = QVBoxLayout(self)
        box.setContentsMargins(8, 6, 8, 6)
        self.line = elastic(QLabel(objectName="note"))
        self.line.setAccessibleName("Experiment progress")
        box.addWidget(self.line)
        row = QHBoxLayout()
        inside = QWidget(objectName="panel")
        charts = self.charts = QHBoxLayout(inside)
        charts.setContentsMargins(0, 0, 0, 0)
        empty = "Run an experiment, or choose a saved one."
        self.success = Dots("Success, 95 % interval", "%", (0, 1), empty)
        self.reward = Dots("Mean reward, 95 % interval", empty=empty)
        self.success_line = Lines("Success, 95 % interval", "", "%", (0, 1))
        self.reward_line = Lines("Mean reward, 95 % interval", "")
        for w in (self.success, self.success_line, self.reward, self.reward_line):
            charts.addWidget(w, 1)
        row.addWidget(scroll(inside), 5)
        self.table = table(["Group", "Controller", "Success", "Reward", "Miss", "Reward per unit",
                             "Computed by"], "Experiment results", 6)
        row.addWidget(self.table, 4)
        box.addLayout(row, 1)
        studio.tested.connect(self.refresh)
        studio.changed.connect(self._project)
        self.refresh()

    def resizeEvent(self, event):
        """Side by side while both charts have room, else one above the other."""
        super().resizeEvent(event)
        self.charts.setDirection(QBoxLayout.Direction.LeftToRight if self.width() >= 700 else QBoxLayout.Direction.TopToBottom)

    def _project(self):
        if self.studio.lab is None:
            self.show_experiment(None)

    def show_experiment(self, experiment):
        self.experiment = experiment
        self.refresh()

    def refresh(self):
        runner = self.studio.runner
        axis = None
        if runner is not None and runner.active:
            now = runner.status
            self.line.setText(f"{runner.name}: {now.done} of {now.total} episodes")
            groups, effects = now.groups, ()
            axis = runner.spec.axis
        elif self.experiment is not None:
            e = self.experiment
            groups, effects, axis = e.groups, e.effects, e.spec.axis
            text = f"{e.name}: {sum(len(g.scores) for g in groups)} episodes in {e.seconds:.1f} s"
            text += f". {sum(g.verified or 0 for g in e.groups) or int(e.verified)} of {e.episodes} episodes repeated exactly." \
                + ("" if e.verified else " Do not compare these results.")
            self.line.setText(text)
        else:
            groups, effects = (), ()
            self.line.setText("")
        numeric = axis is not None and len(axis.values) > 1
        for w in (self.success, self.reward):
            w.setVisible(not numeric)
        for w in (self.success_line, self.reward_line):
            w.setVisible(numeric)
        if numeric:
            for chart, name in ((self.success_line, "success"), (self.reward_line, "reward")):
                chart.axis = FIELDS[axis.name][0] + FIELDS[axis.name][1]
                out = []
                for kind in dict.fromkeys(g.controller for g in groups):
                    mine = sorted((g for g in groups if g.controller == kind), key=lambda g: getattr(g.parameters, axis.name))
                    known = [g.interval if name == "reward" else g.success_interval for g in mine]
                    spread = dict(lows=tuple(a for a, _ in known), highs=tuple(b for _, b in known)) if all(known) else {}
                    out.append(Series(NAMES[kind], COLOURS[kind], tuple(getattr(g.parameters, axis.name) for g in mine),
                                      tuple(getattr(g, name) for g in mine), **spread))
                chart.show_series(out)
        else:
            many = len({g.label for g in groups}) > 1
            labels = [g.label if many else NAMES[g.controller] for g in groups]
            self.success.show_rows((t, g.controller, g.success, *(g.success_interval or (None, None))) for t, g in zip(labels, groups))
            self.reward.show_rows((t, g.controller, g.reward, *g.interval) for t, g in zip(labels, groups))
        slopes = {(x.controller, x.parameter): f"{x.effect:+.3g}" for x in effects}
        fill(self.table, [((g.label, NAMES[g.controller], f"{g.success:.0%}", f"{g.reward:.3f}", f"{g.distance:.3f}",
                            slopes.get((g.controller, g.label.split(" = ")[0]), "–"), g.provider), None) for g in groups])


class Findings(QWidget):
    """Saved experiments and what they rest on."""

    def __init__(self, studio, results):
        super().__init__(objectName="panel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.studio, self.results = studio, results
        box = QVBoxLayout(self)
        box.setContentsMargins(10, 10, 10, 10)
        box.setSpacing(8)
        self.list = table(["Name", "Kind", "Episodes"], "Saved experiments")
        self.list.currentItemChanged.connect(lambda *_: self._select())
        box.addWidget(self.list, 3)
        row = QHBoxLayout()
        self.again = QPushButton("Reproduce")
        self.again.setToolTip("Repeat every recorded episode now and compare the whole trajectory")
        self.again.clicked.connect(self._again)
        row.addWidget(self.again)
        self.verdict = QLabel(objectName="note")
        row.addWidget(self.verdict, 1)
        box.addLayout(row)
        self.details = note()
        self.details.setTextFormat(Qt.TextFormat.RichText)
        box.addWidget(scroll(self.details), 3)
        self.known = ()
        studio.listed.connect(self.refresh)
        studio.changed.connect(self.refresh)
        self.refresh()

    @property
    def record(self):
        item = self.list.currentItem()
        wanted = item.data(0, 0x0100) if item else None
        return next((e for e in self.studio.experiments if e.id == wanted), None)

    def refresh(self):
        rows = list(reversed(self.studio.experiments))
        ids = tuple(e.id for e in rows)
        if ids != self.known:
            fresh = [i for i in ids if i not in self.known]
            chosen = self.record.id if self.record and len(fresh) != 1 else None
            self.known = ids
            self.list.blockSignals(True)
            fill(self.list, [((e.name, KINDS[e.spec.kind][0], sum(len(g.scores) for g in e.groups)), e.id) for e in rows])
            if ids:
                self.list.setCurrentItem(self.list.topLevelItem(ids.index(chosen) if chosen in ids else 0))
            self.list.blockSignals(False)
            self._select(show=False)
        self.again.setEnabled(self.record is not None)

    def _select(self, show=True):
        e = self.record
        self.verdict.setText("")
        self.again.setEnabled(e is not None)
        self.results.show_experiment(e)
        if e is None:
            self.details.setText("Finished experiments are saved here.")
            return
        if show:
            self.studio.show_experiment(e)
        spec = e.spec
        facts = [("Task", self.studio.title(spec.parameters)), ("Seed", spec.seed), ("Physics", e.engine),
                 ("SLAI revision", e.slai[:12]), ("Project revision", e.project_revision),
                 ("Scenario hash", e.groups[0].scenario[:16]), ("Created", e.created[:19].replace("T", " "))]
        facts.append(("Help from outside", escape(str(e.groups[0].conditions or "not recorded"))))
        if spec.policy:
            facts.insert(1, ("Policy", f"{spec.policy.version[:9]}, {spec.policy.parameter_hash[:12]}"))
        if spec.parameters.task == "authored":
            facts.insert(1, ("Environment", spec.parameters.environment[:16]))
        facts += [fact(n, v, spec.parameters.task) for n, v in spec.parameters.model_dump().items() if n in FIELDS]
        self.details.setText("<table cellspacing=6>" + "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in facts)
                             + "</table>")

    def _again(self):
        self.verdict.setText("Repeating…")
        self.studio.reproduce(self.record, lambda same: self.verdict.setText(f"{same}." if same else (
            f"Differs: {same}." if same is not False else "It could not be repeated.")))
