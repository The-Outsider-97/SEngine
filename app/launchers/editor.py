"""Starts the desktop editor. `sengine editor` and this module are the same entry."""

import logging
import sys
from pathlib import Path

from ...bootstrap import main as launch
from ...utils.engine_errors import EngineError


def require_toolkit():
    """The editor packages are optional. Say so before anything else starts."""
    try:
        import moderngl  # noqa: F401
        import PySide6.QtOpenGLWidgets  # noqa: F401
    except ImportError as exc:
        raise EngineError("capability", reason="editor_toolkit") from exc


def installed(folder, environment=None):
    """The SLAI connection of the documented installation, as far as it can be told without a guess.

    `editor`, `worker` and `SLAI` lie side by side. A key counts only when it is the only one,
    because the records of Governance belong to one key.
    """
    environment = Path(environment or sys.prefix)
    base = environment.parent
    python = base / "worker" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    found = {}
    if environment.name == "editor" and python.is_file() and (base / "SLAI" / "src").is_dir():
        found = dict(slai_root=base / "SLAI", worker_python=python)
    keys = [p for p in (folder / "governance.key", *sorted((folder / "keys").glob("*.key"))) if p.is_file()]
    if len(keys) == 1:
        found["key_file"] = keys[0]
    return found


def connection(prefs, link):
    """Each path from the command line, else as saved while it still exists, else as installed."""
    found, paths = installed(prefs.folder), []
    for name in ("slai_root", "worker_python", "key_file", "state_dir"):
        saved = Path(prefs.get(name)) if prefs.get(name) else None
        if saved is not None and name in found and not saved.exists():
            saved = None
        paths.append(link.get(name) or saved or found.get(name))
    return paths


def compose(folder, link, options=None):
    """Build the window on one preference folder. Returns (application, window)."""
    from PySide6.QtCore import QLocale
    from PySide6.QtGui import QIcon, QSurfaceFormat
    from PySide6.QtWidgets import QApplication

    from ..panels.console import Feed
    from ..shell import theme
    from ..shell.editor_shell import Shell
    from ..shell.session import Connection, Session
    from ..shell.workspace_manager import Preferences
    from ..viewport.viewport_host import surface_format

    prefs = Preferences(folder)
    if prefs.store.recovered:
        logging.getLogger("sengine.editor").warning("%s", prefs.store.recovered)
    root, python, key, state = connection(prefs, link)
    if QApplication.instance() is None:
        QSurfaceFormat.setDefaultFormat(surface_format())
        if sys.platform == "win32":
            import ctypes

            # Gives the window its own taskbar icon instead of Python's.
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("SEngine.Editor")
        QLocale.setDefault(QLocale.c())
    app = QApplication.instance() or QApplication(["SEngine"])
    app.setApplicationName("SEngine")
    theme.apply(app, folder / "theme")
    feed = Feed()
    logging.getLogger("sengine").addHandler(feed)
    session = Session(prefs, Connection(root, python, key, state), options)
    icon = QIcon(str(Path(__file__).parents[1] / "resources" / "sengine.svg"))
    window = Shell(session, prefs, feed, icon)
    geometry = prefs.layout("geometry")
    if not (geometry and window.restoreGeometry(geometry)):
        area = app.primaryScreen().availableGeometry()
        window.resize(min(1672, area.width() - 40), min(941, area.height() - 40))
        window.move(area.center() - window.rect().center())
    return app, window


def start(worker_options, options):
    """Open the window and return its exit status."""
    require_toolkit()
    from ..._logging.logger import LoggingSettings, configure_logging, get_logger, shutdown_logging
    from ...settings import load_settings

    project, game = options.pop("project"), options.pop("play", None)
    settings = load_settings(**options)
    folder = Path.home() / ".sengine" / "editor"
    configure_logging(LoggingSettings(level=logging.WARNING, console=False, queue=False,
                                      log_path=folder / "logs" / "editor.log"))
    get_logger("sengine").setLevel(settings.engine.log_level)
    link = dict(slai_root=worker_options["root"], worker_python=worker_options["python"],
                key_file=worker_options["key"], state_dir=worker_options["state_dir"])
    app, window = compose(folder, link, options)
    window.show()
    if project is not None:
        if window.session.open_project(project) and game is not None:
            window.play_environment(game)
    try:
        return app.exec()
    finally:
        get_logger("sengine").removeHandler(window.feed)
        shutdown_logging()


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    return launch(["editor", *args])


if __name__ == "__main__":
    raise SystemExit(main())
