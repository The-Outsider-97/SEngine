"""The one desktop window. It composes panels and commands, and holds no document state."""

import logging
import re
from pathlib import Path

from PySide6.QtCore import QPoint, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QActionGroup, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (
    QApplication, QDockWidget, QFileDialog, QFrame, QHBoxLayout, QInputDialog, QLabel, QMainWindow,
    QMenu, QMenuBar, QMessageBox, QProgressBar, QPushButton, QSizePolicy, QStackedWidget, QTabBar,
    QTabWidget, QToolButton, QVBoxLayout, QWidget,
)

from ...assets import library
from ...simulation import report
from ...utils.engine_errors import EngineError, classify
from ...utils.engine_helpers import project_path
from ..panels.asset_browser import AssetBrowser
from ..panels.console import Console, Diagnostics
from ..panels.experiments import ExperimentSetup, Findings, Results
from ..panels.fields import Choice, button
from ..panels.game import Rounds, RoundSetup, Scorecard
from ..panels.metrics import Metrics
from ..panels.properties import Properties
from ..panels.scenario import Card, Scenario, escaped, subject
from ..panels.scene_outliner import Outliner
from ..panels.timeline import Replay, Timeline
from ..panels.training import Learning, Policies, TrainingSetup
from ..viewport.gizmos import MOVE, ROTATE, SCALE, SELECT
from ..viewport.renderer import MODES
from ..viewport.stage_view import Stage
from ..viewport.viewport_host import Viewport
from ..workspaces import registry
from ..workspaces.workspace import BOTTOM, LEFT, RIGHT
from . import theme
from .dialogs import SHORTCUTS, ConnectionDialog, ProjectDialog
from .session import held

log = logging.getLogger("sengine.editor")
LAYOUT_VERSION = 2
MIN_WIDTH = {"outliner": 200, "scenario": 220, "properties": 356, "timeline": 460, "replay": 400,
             "lesson": 290, "policies": 330, "trial": 290, "findings": 330, "match": 290, "scorecard": 330}
FILTER = "SGEO documents (*.sgeo)"
JSON, CSV = "SEngine evidence (*.json)", "Table (*.csv)"


class TitleBar(QWidget):
    def __init__(self, window):
        super().__init__(objectName="titleBar")
        self.window_ = window
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setFixedHeight(37)
        row = QHBoxLayout(self)
        row.setContentsMargins(14, 0, 0, 0)
        row.setSpacing(0)
        mark = QLabel()
        mark.setPixmap(theme.logo(dark=True).pixmap(QSize(28, 28), window.devicePixelRatioF()))
        row.addWidget(mark)
        row.addSpacing(12)
        row.addWidget(QLabel("SEngine", objectName="product"))
        row.addSpacing(18)
        row.addWidget(rule(18))
        row.addSpacing(18)
        self.document = QLabel(objectName="document")
        row.addWidget(self.document)
        row.addStretch()
        self.state = QLabel(objectName="runtimeState")
        row.addWidget(self.state)
        row.addSpacing(18)
        self.low = button("minimize", tip="Minimize", action=window.showMinimized)
        self.size_ = button("maximize", tip="Maximize", action=self.toggle)
        self.close_ = button("close", tip="Close", action=window.close)
        self.close_.setObjectName("closeWindow")
        for w in (self.low, self.size_, self.close_):
            w.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            row.addWidget(w)

    def toggle(self):
        self.window_.showNormal() if self.window_.isMaximized() else self.window_.showMaximized()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.window_.windowHandle().startSystemMove()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.toggle()


class Grip(QWidget):
    """Resize handle along one edge or corner of the frameless window."""

    def __init__(self, window, edges, cursor):
        super().__init__(window)
        self.edges = edges
        self.setCursor(cursor)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.window().windowHandle().startSystemResize(self.edges)


class DockTitle(QWidget):
    """Panel header. It disappears while the panel is one of several tabs."""

    def __init__(self, dock):
        super().__init__(objectName="dockTitle")
        self.dock = dock
        self.tabbed = False
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 0, 6, 0)
        row.setSpacing(2)
        self.text = QLabel(dock.windowTitle())
        dock.windowTitleChanged.connect(self.text.setText)
        row.addWidget(self.text, 1)
        self.float_ = button("float", tip="Float or dock this panel",
                             action=lambda: dock.setFloating(not dock.isFloating()))
        self.hide_ = button("close", tip="Hide this panel. View > Panels shows it again.", action=dock.hide)
        for w in (self.float_, self.hide_):
            w.setIconSize(QSize(14, 14))
            row.addWidget(w)

    def set_tabbed(self, on):
        if on != self.tabbed:
            self.tabbed = on
            for w in (self.text, self.float_, self.hide_):
                w.setVisible(not on)
            self.updateGeometry()

    def sizeHint(self):
        return QSize(80, 0 if self.tabbed else 34)

    def minimumSizeHint(self):
        return self.sizeHint()


def rule(height=22):
    line = QFrame(objectName="rule")
    line.setFixedSize(1, height)
    return line


class Shell(QMainWindow):
    def __init__(self, session, prefs, feed, icon):
        super().__init__()
        self.session, self.prefs, self.feed = session, prefs, feed
        self.studio = session.studio
        self.setWindowIcon(icon)
        self.setWindowTitle("SEngine")
        self.setObjectName("shell")
        self.setWindowFlag(Qt.WindowType.FramelessWindowHint)
        self.setDockOptions(QMainWindow.DockOption.AllowTabbedDocks | QMainWindow.DockOption.AllowNestedDocks
                            | QMainWindow.DockOption.GroupedDragging)
        self.setTabPosition(Qt.DockWidgetArea.AllDockWidgetAreas, QTabWidget.TabPosition.North)
        self.setMinimumSize(1000, 620)
        self.workspace = None
        self.closing = False
        self.large = None
        self.viewport = Viewport(session)
        self.viewport.colliders = prefs.get("colliders", True)
        self.viewport.forces = prefs.get("forces", False)
        self.viewport.bones = prefs.get("bones", True)
        self.viewport.isolate = prefs.get("isolate", True)
        self.viewport.follow = prefs.get("follow", True)
        self._actions()
        self._head()
        self._centre()
        self._docks()
        self._status()
        self._menus()
        self._grips()
        self._connect()
        self.set_workspace(prefs.get("workspace", "scene"), first=True)
        self._refresh()

    # ---- Actions ----

    def _actions(self):
        self.actions_ = {}
        s, v = self.session, self.viewport

        def add(name, text, work, keys=None, icon=None, tip=None, check=False):
            act = QAction(text, self)
            if icon:
                accent = theme.ACCENT if name in ("run", "train", "trial", "round") else theme.TEXT
                act.setIcon(theme.icon(icon, accent, theme.ACCENT if check else None))
            if keys:
                act.setShortcuts([QKeySequence(k) for k in (keys if isinstance(keys, (list, tuple)) else [keys])])
            act.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
            shown = act.shortcut().toString(QKeySequence.SequenceFormat.NativeText)
            act.setToolTip((tip or text.replace("…", "")) + (f" ({shown})" if shown else ""))
            act.setCheckable(check)
            act.triggered.connect(lambda _=False: work())
            self.addAction(act)
            self.actions_[name] = act
            return act

        add("new", "New project…", self.new_project, "Ctrl+Shift+N")
        add("open_project", "Open project…", self.choose_project, "Ctrl+Shift+O")
        add("open", "Open SGEO", self.choose_document, "Ctrl+O", "open", "Open an SGEO document")
        add("import", "Import SGEO", self.choose_import, "Ctrl+I", "import", "Add an SGEO file to this scene")
        add("save", "Save", s.save, "Ctrl+S", "save", "Save the document to its SGEO file")
        add("save_as", "Save as…", self.save_as, "Ctrl+Shift+S")
        add("keep_part", "Save selection as asset…", self.keep_part, tip="Store the selected objects with their joints, "
            "bodies and clips, so that other scenes can use them")
        add("export", "Export results…", self.export_results, tip="Write the shown run, policy version or experiment to a file")
        add("bring", "Import results…", self.import_results, tip="Add an exported policy or experiment and measure it again")
        add("close_project", "Close project", self.close_project)
        add("exit", "Exit", self.close, "Ctrl+Q")
        add("undo", "Undo", s.undo, "Ctrl+Z", "undo")
        add("redo", "Redo", s.redo, ("Ctrl+Y", "Ctrl+Shift+Z"), "redo")
        add("select_all", "Select all", lambda: s.info and s.select(o.id for o in s.info.objects), "Ctrl+A")
        add("rename", "Rename", lambda: self.outliner.rename(), "F2")
        add("duplicate", "Duplicate", lambda: self.outliner.duplicate(), "Ctrl+D")
        add("delete", "Delete", lambda: self.outliner.remove(), "Delete")
        add("find", "Find object", self.find, "Ctrl+F")
        add("hide", "Hide or show in view", lambda: s.toggle_hidden(s.selection), "H")
        group = QActionGroup(self)
        for name, text, key in ((SELECT, "Select", "Q"), (MOVE, "Move", "W"), (ROTATE, "Rotate", "E"),
                                (SCALE, "Scale", "R")):
            act = add(name, text, lambda name=name: v.set_tool(name), key, name, f"{text} tool", True)
            group.addAction(act)
        self.actions_[SELECT].setChecked(True)
        group = QActionGroup(self)
        for name, tip in (("local", "Handles follow the object"), ("world", "Handles follow the world axes")):
            group.addAction(add(name, name.capitalize(), lambda name=name: v.set_space(name), None, None, tip, True))
        self.actions_["local"].setChecked(True)
        add("reach", "Reach", lambda: v.set_reaching(self.actions_["reach"].isChecked()), "I", "rig",
            "Move an object and let the joints above it follow", True)
        add("space", "Switch local and world", self.switch_space, "X")
        add("play", "Play", self.toggle_play, "Space", "play", "Preview physics. The document does not change.")
        add("run", "Run", self.start_run, "F5", "play", "Run or resume the scenario")
        add("pause", "Pause", self.pause, "F6", "pause", "Pause at the current tick")
        for name, text, work, icon, tip in (
            ("train", "Train", lambda: self.lesson.begin(), "play", "Start a training job (F5)"),
            ("train_pause", "Pause", self.pause_training, "pause", "Pause or resume the job (F6)"),
            ("train_save", "Save version", lambda: self.studio.guard("Save", self.studio.trainer.save), "save",
             "Evaluate the policy as it is now and save it"),
            ("train_stop", "Stop", lambda: self.studio.trainer.stop(), "stop",
             "Save what was learned, evaluate it and end the job. A second time ends at once. (Shift+F5)"),
            ("trial", "Run experiment", lambda: self.trial.begin(), "play", "Measure all groups (F5)"),
            ("trial_stop", "Stop", lambda: self.studio.runner.stop(), "stop", "End without a result (Shift+F5)"),
            ("round", "Start round", self.start_round, "play", "Start a round with this setup (F5)"),
            ("round_pause", "Pause", lambda: self.studio.round.pause(), "pause", "Pause or resume the round (Space)"),
            ("round_stop", "Stop", self.studio.end_round, "stop", "Leave the round without a result (Shift+F5)"),
            ("advise", "Ask Simulation Agent", lambda: self.studio.round.advise(), "search",
             "Pause and let the agent try every legal action"),
            ("accept", "Accept proposal", lambda: self.studio.round.accept(), "check",
             "Execute the best action, if the world has not moved since"),
        ):
            add(name, text, work, icon=icon, tip=tip)
        add("step", "Step", self.step, ".", "step", "Advance one tick")
        add("back", "Previous", self.back, ",")
        add("stop", "Stop", self.stop, "Shift+F5", "stop", "Stop and show the authored scene")
        add("reset", "Back to start", s.reset_run, "Ctrl+R", "reset", "Go back to the start and forget the recording")
        add("key", "Add key", lambda: self.timeline.tracks.add_key(), "K", "key")
        add("frame", "Frame Selection", v.frame, "F", "frame", "Frame the selection")
        add("home", "Home view", self.home, "Home")
        for name, text, yaw, pitch in (("front", "Front", -90, 0), ("right_view", "Right", 0, 0), ("top", "Top", -90, 89.5)):
            add(name, text, lambda yaw=yaw, pitch=pitch: v.look(yaw, pitch))
        add("ortho", "Orthographic", lambda: v.set_ortho(self.actions_["ortho"].isChecked()), "O", check=True)
        for name, text, icon in (("grid", "Grid", "grid"), ("colliders", "Collider outlines", "cube"),
                                 ("forces", "Contacts and forces", None),
                                 ("bones", "Joints and bones", "rig"), ("isolate", "Rig only", "cube"),
                                 ("follow", "Camera follows the model", None)):
            add(name, text, lambda name=name: self.toggle_view(name), None, icon, f"Show {text.lower()}", True)
        self.actions_["grid"].setChecked(v.style_.grid)
        self.actions_["colliders"].setChecked(v.colliders)
        self.actions_["forces"].setChecked(v.forces)
        self.actions_["bones"].setChecked(v.bones)
        self.actions_["isolate"].setChecked(v.isolate)
        self.actions_["follow"].setChecked(v.follow)
        self.actions_["follow"].setToolTip("Stay with a model that travels while it is simulated")
        group = QActionGroup(self)
        for mode in MODES:
            group.addAction(add(f"mode_{mode}", mode, lambda mode=mode: v.set_style(mode=mode), check=True))
        self.actions_[f"mode_{MODES[0]}"].setChecked(True)
        add("large", "Large viewport", self.toggle_large, "F11", "full", "Hide or show all panels", True)
        add("reset_layout", "Reset layout", self.reset_layout)
        add("connection", "SLAI connection…", self.edit_connection)
        add("restart", "Restart SLAI worker", s.restart_worker)
        add("cancel", "Cancel operation", s.cancel, "Ctrl+.")
        add("folder", "Show project folder", lambda: QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(s.project.root))))
        add("shortcuts", "Keyboard and mouse", lambda: self.message("Keyboard and mouse", SHORTCUTS), "F1")
        add("about", "About SEngine", self.about)
        for i, workspace in enumerate(w for w in registry.ALL if w.unavailable is None):
            add(f"go_{workspace.name}", workspace.title, lambda n=workspace.name: self.set_workspace(n), f"Ctrl+{i + 1}")

    def _head(self):
        head = QWidget()
        box = QVBoxLayout(head)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        self.title = TitleBar(self)
        box.addWidget(self.title)
        self.menus = QMenuBar()
        self.menus.setNativeMenuBar(False)
        box.addWidget(self.menus)
        tabs = QWidget(objectName="workspaces")
        tabs.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        row = QHBoxLayout(tabs)
        row.setContentsMargins(6, 0, 6, 0)
        row.setSpacing(0)
        self.tabs = {}
        for workspace in registry.ALL:
            tab = QToolButton()
            tab.setText(workspace.title)
            tab.setCheckable(True)
            tab.setAutoExclusive(True)
            tab.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            tab.setAccessibleName(f"{workspace.title} workspace")
            if workspace.unavailable:
                tab.setEnabled(False)
                tab.setToolTip(workspace.unavailable)
            else:
                tab.clicked.connect(lambda _=False, n=workspace.name: self.set_workspace(n))
            self.tabs[workspace.name] = tab
            row.addWidget(tab)
        row.addStretch()
        box.addWidget(tabs)
        self.commands = QStackedWidget(objectName="commands")
        self.commands.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.commands.setFixedHeight(52)
        self.bars = {}
        for workspace in registry.OPEN.values():
            bar = self._bar(workspace)
            self.bars[workspace.name] = bar
            self.commands.addWidget(bar)
        box.addWidget(self.commands)
        self.setMenuWidget(head)

    def _bar(self, workspace):
        bar = QWidget()
        row = QHBoxLayout(bar)
        row.setContentsMargins(14, 0, 14, 0)
        row.setSpacing(8 if workspace.framed else 6)
        for name in workspace.commands:
            if name is None:
                row.addSpacing(10)
                row.addWidget(rule())
                row.addSpacing(10)
                continue
            plain = name in ("undo", "redo")
            item = self.tool(self.actions_[name], icon_only=plain)
            item.setProperty("framed", workspace.framed and not plain)
            item.setProperty("labelled", not plain and name not in ("local", "world"))
            item.setMinimumHeight(32)
            row.addWidget(item)
            if name in ("local", "world"):
                item.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
                item.setMinimumWidth(66)
                if name == "local":
                    row.addSpacing(-8 if workspace.framed else -2)
        row.addStretch()
        return bar

    def _fit(self):
        """Drop button labels while the command bar is narrower than they need."""
        for bar in self.bars.values():
            row = bar.layout()
            wide = [w for w in bar.findChildren(QToolButton) if w.property("labelled")]
            for style in (Qt.ToolButtonStyle.ToolButtonTextBesideIcon, Qt.ToolButtonStyle.ToolButtonIconOnly):
                for w in wide:
                    w.setToolButtonStyle(style)
                row.invalidate()
                if row.sizeHint().width() <= self.width():
                    break

    def tool(self, action, icon_only=False):
        out = QToolButton()
        out.setDefaultAction(action)
        out.setIconSize(QSize(19, 19))
        out.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly if icon_only
                               else Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        out.setAccessibleName(action.text())
        out.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        return out

    # ---- Centre ----

    def _centre(self):
        self.pages = QStackedWidget()
        self.pages.addWidget(self._welcome())
        area = QWidget()
        box = QVBoxLayout(area)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        self.header = QStackedWidget()
        title = QWidget(objectName="dockTitle")
        title.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        row = QHBoxLayout(title)
        row.setContentsMargins(12, 0, 8, 0)
        row.addWidget(QLabel("Viewport"))
        row.addStretch()
        big = self.tool(self.actions_["large"], True)
        big.setIconSize(QSize(14, 14))
        row.addWidget(big)
        self.header.addWidget(title)
        tools = QWidget(objectName="strip")
        tools.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        row = QHBoxLayout(tools)
        row.setContentsMargins(12, 0, 12, 0)
        row.setSpacing(6)
        for name in (SELECT, MOVE, ROTATE, SCALE, None, "colliders", "grid", None):
            if name is None:
                row.addWidget(rule())
            else:
                item = self.tool(self.actions_[name], True)
                item.setMinimumSize(38, 34)
                row.addWidget(item)
        self.lens = [self._lens()]
        self.lens[0].setMinimumWidth(90)
        self.lens[0].setMaximumWidth(132)
        row.addWidget(self.lens[0], 1)
        row.addStretch(1)
        row.addWidget(self.tool(self.actions_["large"], True))
        more = button("down", tip="View options", action=lambda: self.view_menu.exec(
            more.mapToGlobal(QPoint(0, more.height()))))
        row.addWidget(more)
        self.header.addWidget(tools)
        box.addWidget(self.header)
        self.stage = Stage(self.studio)
        self.views = QStackedWidget()
        self.views.addWidget(self.viewport)
        self.views.addWidget(self.stage)
        box.addWidget(self.views, 1)
        self.pages.addWidget(area)
        self.setCentralWidget(self.pages)
        # Controls over the view.
        self.overlay = {}
        scene = QWidget(self.viewport, objectName="overlay")
        row = QHBoxLayout(scene)
        row.setContentsMargins(0, 0, 0, 0)
        self.lens.append(self._lens())
        self.lens[1].setFixedWidth(126)
        self.shading = Choice("Shading")
        self.shading.setFixedWidth(104)
        self.shading.fill([(m, m) for m in MODES], MODES[0])
        self.shading.chosen.connect(lambda m: self.actions_[f"mode_{m}"].trigger())
        row.addWidget(self.lens[1])
        row.addWidget(self.shading)
        self.overlay["scene"] = scene
        rig = QWidget(self.viewport, objectName="overlay")
        row = QHBoxLayout(rig)
        row.setContentsMargins(0, 0, 0, 0)
        frame = button("center", tip="Frame the selection (F)", action=self.actions_["frame"].trigger)
        row.addWidget(frame)
        for name in ("isolate", "grid"):
            row.addWidget(self.tool(self.actions_[name], True))
        for i in range(row.count()):
            row.itemAt(i).widget().setMinimumSize(38, 34)
        self.overlay["rigging"] = rig
        self.banner = QLabel(self.viewport, objectName="banner")
        self.banner.setTextFormat(Qt.TextFormat.RichText)
        self.card = Card(self.session, self.viewport)
        self.viewport.installEventFilter(self)

    def _lens(self):
        out = Choice("Projection")
        out.fill([("Perspective", False), ("Orthographic", True)], False)
        out.chosen.connect(self.viewport.set_ortho)
        return out

    def eventFilter(self, watched, event):
        if watched is self.viewport and event.type() == event.Type.Resize:
            self._place()
        return False

    def _place(self):
        for name, widget in self.overlay.items():
            widget.adjustSize()
            widget.move(10 if name == "scene" else self.viewport.width() - widget.width() - 12, 8)
        self.banner.adjustSize()
        self.card.adjustSize()
        self.card.move(max(8, (self.viewport.width() - self.card.width()) // 2),
                       max(8, (self.viewport.height() - self.card.height()) // 3))
        self.banner.move(8, 50 if self.workspace and self.workspace.name == "scene" else 8)

    def _welcome(self):
        page = QWidget(objectName="panel")
        page.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        outer = QVBoxLayout(page)
        outer.addStretch()
        box = QVBoxLayout()
        box.setSpacing(12)
        name = QLabel("SEngine")
        name.setStyleSheet("font-size: 26px; font-weight: 600;")
        box.addWidget(name)
        self.link_note = QLabel(objectName="note")
        box.addWidget(self.link_note)
        row = QHBoxLayout()
        for text, action in (("New project…", self.new_project), ("Open project…", self.choose_project),
                             ("SLAI connection…", self.edit_connection)):
            item = QPushButton(text)
            item.clicked.connect(lambda _=False, a=action: a())
            row.addWidget(item)
        row.addStretch()
        box.addLayout(row)
        self.recent_box = QVBoxLayout()
        box.addLayout(self.recent_box)
        line = QHBoxLayout()
        line.addStretch()
        line.addLayout(box)
        line.addStretch()
        outer.addLayout(line)
        outer.addStretch(2)
        return page

    def _show_recent(self):
        while self.recent_box.count():
            self.recent_box.takeAt(0).widget().deleteLater()
        found = [p for p in self.prefs.recent if (p / "project.json").is_file()]
        if found:
            self.recent_box.addWidget(QLabel("Recent projects", objectName="note"))
        for path in found[:6]:
            item = button("folder", f"{path.name}    {path.parent}", str(path),
                          action=lambda p=path: self.session.open_project(p))
            self.recent_box.addWidget(item)

    # ---- Panels ----

    def _docks(self):
        s, v = self.session, self.viewport
        self.outliner = Outliner(s, v)
        self.properties = Properties(s)
        self.assets = AssetBrowser(s, v, self.prefs.folder / "thumbnails")
        self.console = Console(self.feed)
        self.diagnostics = Diagnostics(s, v)
        self.timeline = Timeline(s)
        self.replay = Replay(s)
        self.metrics = Metrics(s)
        self.scenario = Scenario(s)
        studio = self.studio
        self.lesson, self.learning = TrainingSetup(studio), Learning(studio)
        self.policies = Policies(studio, self.learning)
        self.trial, self.results = ExperimentSetup(studio), Results(studio)
        self.findings = Findings(studio, self.results)
        self.match, self.scorecard, self.rounds = RoundSetup(studio), Scorecard(studio), Rounds(studio)
        self.docks = {}
        for name in ("outliner", "scenario", "lesson", "trial", "match", "properties", "policies", "findings",
                     "scorecard", "timeline", "replay", "metrics", "learning", "results", "rounds", "assets", "console",
                     "diagnostics"):
            dock = QDockWidget(name.capitalize(), self)
            dock.setObjectName(name)
            getattr(self, name).setMinimumWidth(MIN_WIDTH.get(name, 0))
            dock.setWidget(getattr(self, name))
            dock.setTitleBarWidget(DockTitle(dock))
            for signal in (dock.dockLocationChanged, dock.topLevelChanged, dock.visibilityChanged):
                signal.connect(lambda *_: self._tabs_later())
            self.docks[name] = dock
            self.addDockWidget(LEFT, dock)
        self.tabs_timer = QTimer(self, singleShot=True, interval=0)
        self.tabs_timer.timeout.connect(self._retitle)

    def _tabs_later(self):
        if hasattr(self, "tabs_timer"):
            self.tabs_timer.start()

    def _retitle(self):
        for dock in self.docks.values():
            mates = [d for d in self.tabifiedDockWidgets(dock) if not d.isHidden()]
            dock.titleBarWidget().set_tabbed(bool(mates) and not dock.isFloating())
        for bar in self._panel_bars():
            bar.setExpanding(False)
            bar.setDrawBase(False)
            bar.setAccessibleName("Panel tabs")
            if not bar.count():  # Qt keeps empty ones and uses them again
                bar.hide()

    def _panel_bars(self):
        return [bar for bar in self.findChildren(QTabBar) if bar.parent() is self]

    def _drop_bars(self):
        """Qt forgets the bars of a layout it replaces, but leaves them on the screen."""
        for bar in self._panel_bars():
            bar.hide()

    def _restore(self, state):
        self._drop_bars()
        return self.restoreState(state, LAYOUT_VERSION)

    def default_layout(self, workspace):
        for dock in self.docks.values():
            dock.setFloating(False)
            self.removeDockWidget(dock)
        self._drop_bars()
        for name, dock in self.docks.items():
            if name not in workspace.panels:
                # Saved layouts only stay exact when they know every panel, hidden ones too.
                self.addDockWidget(LEFT, dock)
                dock.hide()
        last = {}
        for name, (area, _title) in workspace.panels.items():
            dock = self.docks[name]
            if area in last and area == BOTTOM:
                self.tabifyDockWidget(last[area], dock)
            else:
                self.addDockWidget(area, dock)
            dock.show()
            last[area] = dock
        left, right, bottom = workspace.sizes
        by_area = {}
        for name, (area, _title) in workspace.panels.items():
            by_area.setdefault(area, []).append(self.docks[name])
        self.resizeDocks([by_area[LEFT][0], by_area[RIGHT][0]], [left, right], Qt.Orientation.Horizontal)
        self.resizeDocks([by_area[BOTTOM][0]], [bottom + 36], Qt.Orientation.Vertical)
        if len(by_area[LEFT]) > 1:
            self.resizeDocks(by_area[LEFT], list(workspace.heights), Qt.Orientation.Vertical)
        by_area[BOTTOM][0].raise_()
        self._tabs_later()

    def reset_layout(self):
        self.default_layout(self.workspace)

    def set_workspace(self, name, first=False):
        workspace = registry.OPEN[name]
        if self.workspace is workspace:
            return
        if self.large is not None:
            self.toggle_large()
        if self.workspace is not None:
            self._keep_layout()
        self.viewport.cancel_drag()
        previous = self.workspace.name if self.workspace else None
        self.workspace = workspace
        if self.session.playing == "clip" and name != "rigging":
            self.session.play_clip(False)
        elif self.session.playing == "run" and (name == "rigging" or workspace.lab):
            self.session.pause()
        if previous == "game" and self.studio.round is not None:
            self.studio.round.pause(True)
        self.session.workspace = name
        self.views.setCurrentWidget(self.stage if workspace.lab else self.viewport)
        self.stage.set_workspace(name if workspace.lab else None)
        self.tabs[name].setChecked(True)
        self.commands.setCurrentWidget(self.bars[name])
        self.header.setVisible(workspace.header is not None)
        if workspace.header:
            self.header.setCurrentIndex(0 if workspace.header == "title" else 1)
            self.header.setFixedHeight(34 if workspace.header == "title" else 48)
        for key, widget in self.overlay.items():
            widget.setVisible(key == name)
        for area, corner in ((LEFT, Qt.Corner.BottomLeftCorner), (RIGHT, Qt.Corner.BottomRightCorner)):
            self.setCorner(corner, area if area in workspace.side_columns else BOTTOM)
        for key, dock in self.docks.items():
            if key in workspace.panels:
                dock.setWindowTitle(workspace.panels[key][1])
        stored = self.prefs.layout(workspace.layout)
        if not (stored and self._restore(stored)):
            self.default_layout(workspace)
        for key, dock in self.docks.items():
            if key not in workspace.panels:
                dock.hide()
        if name == "rigging" and self.viewport.tool == SCALE:
            self.actions_[SELECT].trigger()
        grid = self.prefs.get(f"grid.{name}", name == "rigging")
        self.viewport.set_style(grid=grid)
        self.actions_["grid"].setChecked(grid)
        self.prefs.set(workspace=name)
        self.outliner.set_workspace(name)
        self.session.posed.emit()
        self.session.playback.emit()
        if not first and not workspace.lab and "rigging" in (name, previous) and self.session.info is not None and self.viewport.loaded:
            self.viewport.home()
        self._place()
        self._refresh()
        self._tabs_later()
        (self.stage.view if workspace.lab else self.viewport).setFocus()

    def _keep_layout(self):
        self.prefs.set_layout(self.workspace.layout, bytes(self.saveState(LAYOUT_VERSION)))

    def toggle_large(self):
        """Give the whole window to the view, then restore the panels."""
        if self.large is None:
            self.large = bytes(self.saveState(LAYOUT_VERSION))
            for dock in self.docks.values():
                dock.hide()
        else:
            state, self.large = self.large, None
            self._restore(state)
        self.actions_["large"].setChecked(self.large is not None)
        self._tabs_later()

    # ---- Status and menus ----

    def _status(self):
        bar = QWidget(objectName="status")
        bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        bar.setFixedHeight(32)
        row = QHBoxLayout(bar)
        row.setContentsMargins(20, 0, 12, 0)
        row.setSpacing(14)
        self.light = QLabel()
        self.light.setFixedSize(12, 12)
        self.facts = QLabel()
        self.facts.setAccessibleName("Status")
        self.notice = QLabel()
        self.notice.setAccessibleName("Last message")
        self.notice.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.busy = QProgressBar()
        self.busy.setRange(0, 0)
        self.busy.setFixedWidth(90)
        self.busy.setTextVisible(False)
        self.stop_job = button("close", tip="Cancel this operation (Ctrl+.)", action=self.session.cancel)
        self.stop_job.setIconSize(QSize(12, 12))
        row.addWidget(self.light)
        row.addWidget(self.facts)
        row.addWidget(self.notice, 1)
        row.addWidget(self.busy)
        row.addWidget(self.stop_job)
        self.notice_timer = QTimer(self, singleShot=True)
        self.notice_timer.timeout.connect(lambda: self.notice.setText(""))
        holder = QDockWidget()  # the status strip is a plain widget under the docks
        holder.deleteLater()
        status = self.statusBar()
        status.setSizeGripEnabled(False)
        status.setStyleSheet("QStatusBar { background: %s; border: none; } QStatusBar::item { border: none; }" % theme.TITLE)
        status.setContentsMargins(0, 0, 0, 0)
        status.addWidget(bar, 1)

    def _menus(self):
        a = self.actions_

        def fill(menu, names):
            for name in names:
                menu.addSeparator() if name is None else menu.addAction(a[name])
            return menu

        file = fill(self.menus.addMenu("File"), ("new", "open_project"))
        self.recent_menu = file.addMenu("Recent projects")
        self.recent_menu.aboutToShow.connect(self._recent)
        fill(file, (None, "open", "import", None, "save", "save_as", "keep_part", None, "export", "bring", None,
                    "close_project", "exit"))
        edit = fill(self.menus.addMenu("Edit"), ("undo", "redo", None))
        self.add_menu = edit.addMenu("Add")
        for text, kind in (("Group", "group"), ("Box", "box"), ("Sphere", "sphere"), ("Cylinder", "cylinder"),
                           ("Camera", "camera"), ("Sun light", "sun"), ("Point light", "point")):
            self.add_menu.addAction(text, lambda kind=kind: self.outliner.add(kind))
        fill(edit, (None, "rename", "duplicate", "delete", None, "select_all", "find", None, SELECT, MOVE, ROTATE,
                    SCALE, "space", None, "key"))
        view = self.menus.addMenu("View")
        self.view_menu = QMenu(self)
        for menu in (view, self.view_menu):
            fill(menu, ("frame", "home", None, "front", "right_view", "top", "ortho", None))
            shading = menu.addMenu("Shading")
            for mode in MODES:
                shading.addAction(a[f"mode_{mode}"])
            fill(menu, ("grid", "colliders", "forces", "follow", "bones", "isolate", "hide"))
        view.addSeparator()
        self.panel_menu = view.addMenu("Panels")
        self.panel_menu.aboutToShow.connect(self._panels)
        fill(view, ("large", "reset_layout", None, *(f"go_{n}" for n in registry.OPEN)))
        fill(self.menus.addMenu("Project"), ("connection", "restart", "cancel", None, "folder"))
        fill(self.menus.addMenu("Help"), ("shortcuts", "about"))

    def _recent(self):
        self.recent_menu.clear()
        for path in self.prefs.recent:
            self.recent_menu.addAction(str(path), lambda p=path: self.open_project(p)).setEnabled(
                (path / "project.json").is_file())

    def _panels(self):
        self.panel_menu.clear()
        for name in self.workspace.panels:
            self.panel_menu.addAction(self.docks[name].toggleViewAction())

    def _grips(self):
        e, c = Qt.Edge, Qt.CursorShape
        self.grips = [(Grip(self, edges, cursor), edges) for edges, cursor in (
            (e.LeftEdge, c.SizeHorCursor), (e.RightEdge, c.SizeHorCursor), (e.TopEdge, c.SizeVerCursor),
            (e.BottomEdge, c.SizeVerCursor), (e.TopEdge | e.LeftEdge, c.SizeFDiagCursor),
            (e.BottomEdge | e.RightEdge, c.SizeFDiagCursor), (e.TopEdge | e.RightEdge, c.SizeBDiagCursor),
            (e.BottomEdge | e.LeftEdge, c.SizeBDiagCursor))]

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()
        w, h, n = self.width(), self.height(), 5
        e = Qt.Edge
        for grip, edges in self.grips:
            corner = len([x for x in (e.LeftEdge, e.RightEdge, e.TopEdge, e.BottomEdge) if edges & x]) == 2
            size = 10 if corner else n
            x = 0 if edges & e.LeftEdge else w - size if edges & e.RightEdge else 10
            y = 0 if edges & e.TopEdge else h - size if edges & e.BottomEdge else 10
            grip.setGeometry(x, y, size if edges & (e.LeftEdge | e.RightEdge) else w - 20,
                             size if edges & (e.TopEdge | e.BottomEdge) else h - 20)
            grip.setVisible(not self.isMaximized() and not self.isFullScreen())
            grip.raise_()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == event.Type.WindowStateChange and hasattr(self, "title"):
            big = self.isMaximized()
            self.title.size_.setIcon(theme.icon("restore" if big else "maximize"))
            self.title.size_.setToolTip("Restore" if big else "Maximize")

    # ---- State ----

    def _connect(self):
        s, v = self.session, self.viewport
        for signal in (s.opened, s.changed, s.selected, s.jobs, s.connection, s.history, s.playback):
            signal.connect(self._refresh)
        for signal in (self.studio.changed, self.studio.trained, self.studio.tested, self.studio.played,
                       self.studio.listed, self.studio.staged, self.studio.bench.changed):
            signal.connect(self._refresh)
        s.noticed.connect(self.show_notice)
        s.diverged.connect(self.diverged)
        s.guarded.connect(self.guarded)
        s.consent = self.independent
        v.menu.connect(lambda point: self.outliner.menu().exec(point))
        v.dropped.connect(self.place)
        v.measured.connect(self.measure)
        v.tool_changed.connect(lambda _: self._refresh())
        v.view_changed.connect(self._view)
        self.properties.measure.connect(v.begin_measure)
        self.properties.look.connect(v.look_through)
        self.properties.locate.connect(self.locate)
        forces = self.actions_["forces"]
        self.scenario.measures.setChecked(forces.isChecked())
        self.scenario.measures.clicked.connect(lambda _: forces.trigger())
        forces.toggled.connect(self.scenario.measures.setChecked)
        self.scenario.game.connect(lambda: self.set_workspace("game"))
        self.outliner.keep.connect(self.keep_part)
        self.assets.open_file.connect(self.open_document)
        self.assets.place_file.connect(lambda name: self.place(name, (*v.camera.target[:2], 0.0)))

    def _view(self):
        for lens in self.lens:
            lens.fill([("Perspective", False), ("Orthographic", True)], self.viewport.camera.ortho)
        self.actions_["ortho"].setChecked(self.viewport.camera.ortho)
        self.shading.fill([(m, m) for m in MODES], self.viewport.style_.mode)

    def _refresh(self):
        s, a = self.session, self.actions_
        if self.workspace is None:
            return
        if s.trouble is None and self.notice.text().startswith("Simulation: "):
            self.notice.clear()  # the cause is gone
        project, info = s.project is not None, s.info
        page = 1 if project else 0
        if self.pages.currentIndex() != page or not project:
            self.pages.setCurrentIndex(page)
            missing = s.link.missing()
            self.link_note.setText(f"SLAI worker is not configured. {missing}" if missing else "SLAI worker is configured.")
            self._show_recent()
        name = info.name if info and info.name else (s.project.root.name if project else "No project")
        self.title.document.setText(name + (" *" if s.dirty else ""))
        self.setWindowTitle(f"{name}{' *' if s.dirty else ''} - SEngine")
        job = s.job
        lab = self.workspace.lab
        busy = self.studio.lab is not None and self.studio.lab.busy()
        if job:
            state = job.label + "…"
        elif busy:
            training = self.studio.trainer is not None and self.studio.trainer.active
            state = "Training" if training else "Experiment running"
        elif s.playing:
            state = "Simulation running" if s.playing == "run" else "Playing clip"
        elif info:
            state = "Unsaved changes" if s.dirty else "All changes saved"
        else:
            state = ""
        self.title.state.setText(state)
        self.busy.setVisible(job is not None or busy)
        self.stop_job.setVisible(job is not None)
        facts = list(self.workspace.status(s)) if info or lab and project else (
            [f"SLAI worker: {s.worker_state()[1]}"] if project else ["No project open"])
        simulation = self.workspace.name == "simulation"
        self.facts.setText(("    |    " if simulation else "   •   ").join(facts))
        level = s.worker_state()[0]
        self.light.setVisible(simulation or level == "error")
        colour = theme.DANGER if level == "error" or simulation and s.trouble is not None else theme.ACCENT if s.playing == "run" else theme.OK
        self.light.setStyleSheet(f"background: {colour}; border-radius: 6px;")
        editable, some = s.editable and not lab, bool(s.selection)
        shown = info is not None and not lab
        ready = s.asset is not None and not lab
        rigging = self.workspace.name == "rigging"
        for names, on in (
            (("save",), info is not None and s.dirty and s.playing != "run"),
            (("save_as",), info is not None and s.playing != "run"),
            (("import", "select_all", "find"), editable), (("open", "close_project", "folder"), project),
            (("undo",), s.can("undo")), (("redo",), s.can("redo")),
            (("keep_part",), editable and some), (("export",), self._exported() is not None),
            (("bring",), project and self.studio.allowed or project and self.workspace.name == "experiment"),
            (("rename",), editable and len(s.selection) == 1), (("duplicate", "delete"), editable and some),
            (("hide",), some and not lab), ((SELECT, MOVE, ROTATE, "local", "world", "space"), shown),
            ((SCALE,), shown and not rigging),
            (("play",), ready or lab and project), (("run",), ready and s.playing != "run" or self._can_start()),
            (("pause",), s.playing is not None or lab and project),
            (("step", "back"), ready or lab and project),
            (("stop",), s.run is not None and not lab or self._can_stop()), (("reset",), s.run is not None and not lab), (("key",), editable and rigging and s.clip is not None),
            (("frame", "front", "right_view", "top"), shown), (("home",), shown or lab),
            (("restart",), project), (("cancel",), bool(s.queue)),
        ):
            for name in names:
                a[name].setEnabled(on)
        self._lab_actions()
        self.add_menu.setEnabled(editable)
        playing = s.playing is not None
        a["play"].setText("Pause" if playing else "Play")
        a["play"].setIcon(theme.icon("pause" if playing else "play"))
        a["run"].setText("Resume" if s.run and 0 < s.run_tick < s.run.total and not playing else "Run")
        for name, tip in (("undo", "Undo"), ("redo", "Redo")):
            a[name].setToolTip(f"{tip} ({a[name].shortcut().toString()})")
        self._banner()

    def _banner(self):
        s = self.session
        show = s.run is not None and self.workspace.name in ("scene", "simulation")
        if show:
            state = "Running" if s.playing == "run" else (
                "Finished" if s.run_tick >= s.run.total else "Replay" if s.run_tick < s.run.tick else "Paused")
            if not s.playing and s.run_tick == 0:
                state = "At start"
            sign = "▶" if s.playing == "run" else "❚❚"
            self.banner.setText(f"{sign}&nbsp;&nbsp; Simulation preview · <b>{state}</b>")
        elif self.workspace.name == "simulation" and s.asset is not None and s.trouble is None:
            show = True
            self.banner.setText("Preparing the physics…" if s.building is not None else
                                f"Press <b>▶ Run</b> to simulate {escaped(subject(s.info))}")
        self.banner.setVisible(show)
        self.card.refresh(self.workspace.name in ("scene", "simulation"))
        self._place()

    def show_notice(self, level, text):
        colour = {"error": theme.DANGER, "warning": theme.ACCENT_INK}.get(level, theme.MUTED)
        self.notice.setStyleSheet(f"color: {colour};")
        self.notice.setText(text)
        self.notice.setToolTip(text)
        if level == "warning":
            log.warning("%s", text)
        elif level == "info":
            log.info("%s", text)
        self.notice_timer.start(6000 if level == "info" else 15000)

    # ---- Commands ----

    def switch_space(self):
        self.actions_["world" if self.viewport.space == "local" else "local"].trigger()

    def toggle_view(self, name):
        on = self.actions_[name].isChecked()
        if name == "grid":
            self.viewport.set_style(grid=on)
            self.prefs.store.update({f"grid.{self.workspace.name}": on})
            return
        setattr(self.viewport, name, on)
        self.viewport.refresh()
        self.prefs.set(**{name: on})

    def toggle_play(self):
        s = self.session
        if self.workspace.lab:
            self.studio.round.pause() if self.stage.live is not None else self.stage.toggle()
        elif self.workspace.name == "rigging":
            s.play_clip(s.playing != "clip")
        elif s.playing == "run":
            s.pause()
        else:
            s.play_run()

    def pause(self):
        name = self.workspace.name
        if name == "training" and self.studio.trainer is not None and self.studio.trainer.active:
            self.pause_training()
            return
        if self.workspace.lab:
            self.toggle_play()
            return
        self.session.play_clip(False) if self.session.playing == "clip" else self.session.pause()

    def _can_start(self):
        """Whether F5 can start what this workspace runs."""
        name, studio = self.workspace.name, self.studio
        if name == "game":
            return studio.unplayable() is None
        return self.workspace.lab and studio.why_not() is None and (name != "training" or studio.allowed)

    def _can_stop(self):
        name, studio = self.workspace.name, self.studio
        job = {"training": studio.trainer, "experiment": studio.runner, "game": studio.round}.get(name)
        return job is not None and job.active

    def _lab_actions(self):
        a, studio = self.actions_, self.studio
        trainer, now = studio.trainer, studio.round
        training = trainer is not None and trainer.active
        busy = studio.lab is not None and studio.lab.busy()
        idle = studio.why_not() is None
        for name, on in (("train", idle and studio.allowed), ("train_pause", training), ("train_save", training),
                         ("train_stop", training), ("trial", idle), ("trial_stop", busy and not training),
                         ("round", studio.unplayable() is None), ("round_stop", now is not None),
                         ("round_pause", now is not None and now.state in ("running", "paused")),
                         ("advise", now is not None and now.driver == "player" and now.state in ("running", "paused")
                          and not studio.session.link.missing()),
                         ("accept", now is not None and now.advice is not None and now.state == "paused")):
            a[name].setEnabled(on)
        for name, held in (("train_pause", training and trainer.held),
                           ("round_pause", now is not None and now.state == "paused")):
            a[name].setText("Resume" if held else "Pause")
            a[name].setIcon(theme.icon("play" if held else "pause"))

    def start_run(self):
        begin = {"training": self.lesson.begin, "experiment": self.trial.begin, "game": self.start_round}
        begin.get(self.workspace.name, self.session.play_run)()

    def start_round(self):
        if self.match.begin() is not None:
            self.stage.view.setFocus()

    def play_environment(self, wanted):
        """Open the game of a user-defined environment, named by its title or identity, and start a round.

        Without a SLAI worker the scene cannot be compiled, so its last frozen version is played.
        """
        studio, bench = self.studio, self.studio.bench
        if studio.lab is None:
            return
        name = next((n for n, d in bench.rows.items() if wanted in (d.name, str(d.id), n)), None)
        frozen = [c for c in studio.lab.environments.all() if c.definition.id.hex == name]
        if name is None or self.session.link.missing() and not frozen:
            self.show_notice("error", f"Play: {classify(EngineError('reference', reason='environment_missing'))}")
            return
        self.set_workspace("game")

        def begin(ready=name):
            # A scene that is still opening can ask for another preparation. Its signal follows.
            if ready == name and studio.task in (name, *(c.key for c in frozen)) and studio.unplayable() is None:
                bench.prepared.disconnect(begin)
                self.match.play_yourself()
                self.start_round()

        bench.prepared.connect(begin)
        if self.session.link.missing():
            newest = next((c for c in frozen if c.definition == bench.rows[name]), frozen[-1])
            studio.choose(newest.key)
            begin()
        else:
            studio.choose(name)

    def pause_training(self):
        trainer = self.studio.trainer
        trainer.resume() if trainer.held else trainer.pause()
        self._refresh()

    def stop(self):
        name = self.workspace.name
        if name == "training":
            self.studio.trainer.stop()
        elif name == "experiment":
            self.studio.runner.stop()
        elif name == "game":
            self.studio.end_round()
        else:
            self.session.stop()

    def step(self):
        if self.workspace.lab:
            self.stage.step(1)
            return
        self.timeline.jump(1) if self.workspace.name == "rigging" else self.session.step_run()

    def back(self):
        if self.workspace.lab:
            self.stage.step(-1)
            return
        if self.workspace.name == "rigging":
            self.timeline.jump(-1)
        elif self.session.run:
            self.session.scrub(self.session.run_tick - 1)

    def home(self):
        if self.workspace.lab:
            self.stage.view.home()
        elif self.session.info:
            self.viewport.home()

    def find(self):
        self.docks["outliner"].show()
        self.outliner.find()

    def locate(self, file):
        self.docks["assets"].show()
        self.docks["assets"].raise_()
        if not self.assets.locate(file):
            self.show_notice("info", f"{file} is not among this project's files.")

    def measure(self, a, b):
        def done(distance, agent):
            text = f"{distance:.3f} m"
            self.viewport.show_measurement(a, b, text)
            self.properties.spatial.show_result(f"{text}, computed by {agent}")
            log.info("distance %.6f m from %s", distance, agent)

        self.session.measure(a, b, done)

    # ---- Files ----

    def new_project(self):
        start = self.prefs.recent[0].parent if self.prefs.recent else Path.home() / "SEngine"
        dialog = ProjectDialog(self, start)
        if not dialog.exec() or not self.leave():
            return
        try:
            dialog.root().parent.mkdir(parents=True, exist_ok=True)
            files = library.template(dialog.template.currentData())
        except (EngineError, OSError) as exc:
            self.show_notice("error", f"New project: {classify(exc)}")
            return
        self.connected()
        self.session.create_project(dialog.root(), files)

    def choose_project(self):
        start = str(self.prefs.recent[0].parent) if self.prefs.recent else str(Path.home())
        chosen = QFileDialog.getExistingDirectory(self, "Open project", start)
        if chosen:
            self.open_project(Path(chosen))

    def open_project(self, root):
        if self.leave():
            self.connected()
            self.session.open_project(root)

    def close_project(self):
        if self.leave():
            self.session.close_project()

    def _inside(self, path):
        """Project-relative name, or None for a file elsewhere."""
        root = self.session.project.root
        path = Path(path).resolve()
        return path.relative_to(root).as_posix() if path.is_relative_to(root) else None

    def choose_document(self):
        chosen, _ = QFileDialog.getOpenFileName(self, "Open SGEO", str(self.session.project.root / "assets"), FILTER)
        if chosen:
            self.open_document(self._inside(chosen) or chosen)

    def open_document(self, name):
        """Open a project file, or bring a copy of an outside file into the project."""
        if not self.connected():
            return
        if self.session.playing:
            self.session.stop()
        path = Path(name)
        if not path.is_absolute():
            if name != self.session.path:
                self.session.open_document(name)
            return
        try:
            data = self.session.documents.read(path)
            self.session.open_copy(data, path.stem[:255], self._free(path.name))
        except (EngineError, OSError) as exc:
            self.show_notice("error", f"Open {path.name}: {classify(exc)}")

    def _free(self, name):
        """An unused file name under assets/."""
        stem, n = Path(name).stem, 2
        out = f"assets/{stem}.sgeo"
        while (self.session.project.root / out).exists():
            out, n = f"assets/{stem}_{n}.sgeo", n + 1
        return out

    def choose_import(self):
        chosen, _ = QFileDialog.getOpenFileName(self, "Import SGEO", str(self.session.project.root / "assets"), FILTER)
        if chosen:
            self.place(self._inside(chosen) or chosen, (0.0, 0.0, 0.0))

    def place(self, name, position):
        """Add a project asset or an outside file to the scene."""
        if not self.connected():
            return
        if self.session.info is None:  # no scene yet that could take it
            self.open_document(name)
            return
        path = Path(name)
        try:
            if not path.is_absolute():
                path = project_path(self.session.project.root, name, file=True)
            data = self.session.documents.read(path)
        except (EngineError, OSError) as exc:
            self.show_notice("error", f"Import {path.name}: {classify(exc)}")
            return
        info = self.session.info
        roots = [o.id for o in info.objects if o.parent is None]
        parent = roots[0] if len(roots) == 1 and self.session.object(roots[0]).kind == "group" else None
        self.session.place(data, path.name, position, parent)

    def _exported(self):
        """What the shown workspace can write to a file: (suggested name, formats, how to write it), or None."""
        s, studio, name = self.session, self.studio, self.workspace.name
        if name in ("scene", "simulation"):
            run = s.run
            if run is None or s.playing == "run":
                return None
            stem = f"{Path(s.path or 'scene').stem}-{self.scenario.title()}-{s.run_settings.seed}"
            return stem, (JSON, CSV), lambda path: s.submit(f"Export {path.name}", lambda: report.save(run, path),
                                                            lambda _: self.show_notice("info", f"Exported {path.name}"))
        if studio.lab is None:
            return None
        if name == "training":
            saved = self.policies.record
            if saved is None or s.link.missing():
                return None
            version = saved.checkpoint.version
            return f"{saved.name}-{version[:9]}", (JSON,), lambda path: studio.export_policy(self.policies.model, version, path)
        if name == "experiment":
            found = self.findings.record
            return found and (found.name, (JSON, CSV), lambda path: studio.export_experiment(found, path))
        return None

    def export_results(self):
        stem, formats, write = self._exported()
        stem = re.sub(r"[^\w-]+", "-", stem).strip("-").lower() or "results"
        chosen, kind = QFileDialog.getSaveFileName(self, "Export results", str(Path.home() / f"{stem}.json"), ";;".join(formats))
        if chosen:
            path = Path(chosen)
            if path.suffix.lower() not in (".json", ".csv") or path.suffix.lower() == ".csv" and CSV not in formats:
                path = path.with_name(path.name + (".csv" if kind == CSV else ".json"))
            write(path.resolve())

    def import_results(self):
        chosen, _ = QFileDialog.getOpenFileName(self, "Import results", str(Path.home()), JSON)
        if chosen:
            self.studio.bring(Path(chosen).resolve())

    def keep_part(self):
        s = self.session
        name = s.object(s.roots(s.selection)[0]).name
        start = self._free(re.sub(r"[^\w-]+", "_", name).strip("_").lower() or "part")
        name, ok = QInputDialog.getText(self, "Save selection as asset", "File inside the project", text=start)
        name = name.strip().replace("\\", "/")
        if not ok or not name:
            return
        if not name.lower().endswith(".sgeo"):
            name += ".sgeo"
        try:
            target = project_path(s.project.root, name)
            if target.exists():
                raise EngineError("conflict", reason="protected")
            target.parent.mkdir(parents=True, exist_ok=True)
        except (EngineError, OSError) as exc:
            self.show_notice("error", f"Save selection as asset: {classify(exc)}")
            return
        s.keep_part(name)

    def save_as(self):
        start = self._free(Path(self.session.path or "scene.sgeo").name)
        name, ok = QInputDialog.getText(self, "Save as", "File inside the project", text=start)
        name = name.strip().replace("\\", "/")
        if not ok or not name:
            return
        if not name.lower().endswith(".sgeo"):
            name += ".sgeo"
        try:
            target = project_path(self.session.project.root, name)
            target.parent.mkdir(parents=True, exist_ok=True)
        except (EngineError, OSError) as exc:
            self.show_notice("error", f"Save as: {classify(exc)}")
            return
        self.session.save(name)

    def guarded(self, path):
        """Saving would have replaced the editable model, so choose another file."""
        log.info("%s holds an editable SPADRA model and stays", path)
        self.save_as()

    def independent(self, info):
        """Whether to go on with a version that SPADRA Modeller no longer owns. Asked before its first edit."""
        owner = info.authoring
        box = QMessageBox(self)
        box.setWindowTitle(f"{owner.app} owns this model")
        box.setText("Make an independent version to edit it here?")
        box.setInformativeText(
            f"{owner.app} writes these objects again whenever it saves, so edits made here would be lost there.\n\n"
            f"An independent version keeps the objects, animations and everything trained on them. "
            f"It no longer has: {held(owner)}.\n\nThe original file stays as it is, and Undo returns to it.")
        make = box.addButton("Make independent version", QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        return box.clickedButton() is make

    def diverged(self, path):
        box = QMessageBox(self)
        box.setWindowTitle("File changed outside SEngine")
        box.setText(f"{path} differs from every checkpoint in this project.")
        box.setInformativeText("Open the file as a separate document, or keep working from the last checkpoint?")
        copy = box.addButton("Open as new document", QMessageBox.ButtonRole.AcceptRole)
        keep = box.addButton("Use last checkpoint", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        if box.clickedButton() is copy:
            data = self.session.documents.read(project_path(self.session.project.root, path, file=True))
            self.session.open_copy(data, Path(path).stem, self._free(Path(path).name))
        elif box.clickedButton() is keep:
            self.session.open_document(path, trust=False)

    # ---- Dialogs and closing ----

    def connected(self):
        """Ask for the SLAI connection where it is needed first. False when it is still missing."""
        if self.session.link.missing():
            self.edit_connection()
            return not self.session.unconnected()
        return True

    def edit_connection(self):
        dialog = ConnectionDialog(self, self.session.link, self.prefs.folder)
        if dialog.exec():
            link = dialog.link()
            self.prefs.set(slai_root=str(link.root), worker_python=str(link.python), key_file=str(link.key),
                           state_dir=str(link.state or ""))
            self.session.configure(link)

    def message(self, title, text):
        box = QMessageBox(self)
        box.setWindowTitle(title)
        box.setTextFormat(Qt.TextFormat.RichText)
        box.setText(text)
        box.exec()

    def about(self):
        from importlib.metadata import version

        worker = self.session.worker
        commit = worker.hello.commit if worker else "not connected"
        self.message("About SEngine", f"<b>SEngine {version('sengine')}</b><br>Renderer: "
                     f"{self.viewport.info.get('GL_RENDERER', 'not started')}<br>SLAI: {commit}")

    def leave(self):
        """Ask about running jobs and unsaved changes. False keeps the current project open."""
        s = self.session
        if self.studio.lab is not None and self.studio.lab.busy():
            box = QMessageBox(self)
            box.setWindowTitle("A job is running")
            box.setText("Stop the running job and close the project?")
            box.setInformativeText("Saved policy versions stay. Learning since the last saved version is lost.")
            end = box.addButton("Stop the job", QMessageBox.ButtonRole.DestructiveRole)
            box.addButton(QMessageBox.StandardButton.Cancel)
            box.exec()
            if box.clickedButton() is not end:
                return False
        if not s.dirty:
            return True
        box = QMessageBox(self)
        box.setWindowTitle("Unsaved changes")
        box.setText(f"Save changes to {s.path}?")
        box.setInformativeText("Edits stay in the project as checkpoints and return when you open it again.")
        save = box.addButton("Save", QMessageBox.ButtonRole.AcceptRole)
        later = box.addButton("Leave unsaved", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(save)
        box.exec()
        if box.clickedButton() is save:
            s.save()
            return self.settle() and not s.dirty
        if box.clickedButton() is later:
            return self.settle()
        return False

    def settle(self, seconds=30):
        """Let queued commits finish, with the window still responsive."""
        import time

        end = time.monotonic() + seconds
        while [j for j in self.session.queue if not j.quiet] and time.monotonic() < end:
            QApplication.processEvents()
            time.sleep(0.01)
        return not [j for j in self.session.queue if not j.quiet]

    def closeEvent(self, event):
        if self.closing:
            event.accept()
            return
        self.viewport.cancel_drag()
        if not self.leave():
            event.ignore()
            return
        if self.large is not None:
            self.toggle_large()
        self._keep_layout()
        self.prefs.set_layout("geometry", bytes(self.saveGeometry()))
        self.closing = True
        self.hide()
        self.session.shutdown()
        event.accept()


__all__ = ["Shell"]
