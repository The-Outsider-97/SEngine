"""Operator preferences and window layouts, kept outside projects."""

import base64
import json
from pathlib import Path

from applications.tools.storage import Pref, Prefs

from ...domain.contracts.simulation import RunSettings

LONG = 1 << 18
WORKSPACES = ("scene", "rigging", "simulation", "training", "game", "experiment")
SCHEMA = {
    "recent": Pref(str, max_len=LONG),
    "projects": Pref(str, max_len=LONG),
    "saved": Pref(str, max_len=LONG),
    "geometry": Pref(str, max_len=LONG),
    **{f"layout.{name}": Pref(str, max_len=LONG) for name in WORKSPACES},
    "layout.simulation.2": Pref(str, max_len=LONG),  # the Simulate panel came to the top
    "workspace": Pref(str, allowed=WORKSPACES),
    "slai_root": Pref(str, max_len=4096),
    "worker_python": Pref(str, max_len=4096),
    "key_file": Pref(str, max_len=4096),
    "state_dir": Pref(str, max_len=4096),
    **{f"grid.{name}": Pref(bool) for name in WORKSPACES},
    "colliders": Pref(bool),
    "forces": Pref(bool),
    "bones": Pref(bool),
    "isolate": Pref(bool),
    "follow": Pref(bool),
}


class Preferences:
    """Typed access to the preference file. Damaged content falls back to defaults."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.store = Prefs(folder / "preferences.json", SCHEMA)

    def get(self, name, default=None):
        return self.store.snapshot().get(name, default)

    def set(self, **values):
        self.store.update({k.replace("__", "."): v for k, v in values.items()})

    def _map(self, name, kind=dict):
        try:
            value = json.loads(self.get(name, "") or ("{}" if kind is dict else "[]"))
        except ValueError:
            return kind()
        return value if isinstance(value, kind) else kind()

    # ---- Projects ----

    @property
    def recent(self):
        return [Path(p) for p in self._map("recent", list) if isinstance(p, str)][:10]

    def remember(self, root):
        paths = [str(root)] + [str(p) for p in self.recent if p != root]
        self.set(recent=json.dumps(paths[:10]))

    def _project(self, identity):
        value = self._map("projects").get(str(identity))
        return value if isinstance(value, dict) else {}

    def _set_project(self, identity, **values):
        projects = self._map("projects")
        entry = {**self._project(identity), **values}
        projects.pop(str(identity), None)
        projects[str(identity)] = entry
        while len(projects) > 50:
            del projects[next(iter(projects))]
        self.set(projects=json.dumps(projects))

    def document(self, identity):
        name = self._project(identity).get("document")
        return name if isinstance(name, str) else None

    def set_document(self, identity, path):
        self._set_project(identity, document=path)

    def run_settings(self, identity):
        """What a project ran last. Settings from before there were actions keep all but their kind of test."""
        kept = self._project(identity).get("run")
        kept = dict(kept) if isinstance(kept, dict) else {}
        if "action" not in kept:
            kept["scenario"] = "auto"
        try:
            return RunSettings.model_validate(kept)
        except ValueError:
            return RunSettings(scenario="auto")

    def set_run_settings(self, identity, settings):
        self._set_project(identity, run=settings.model_dump(mode="json"))

    def saved(self, document):
        """Hash of the file this editor wrote last for a document."""
        value = self._map("saved").get(str(document))
        return value if isinstance(value, str) else None

    def set_saved(self, document, sha256):
        saved = self._map("saved")
        saved.pop(str(document), None)
        saved[str(document)] = sha256
        while len(saved) > 200:
            del saved[next(iter(saved))]
        self.set(saved=json.dumps(saved))

    # ---- Window ----

    def layout(self, name):
        value = self.get(name)
        try:
            return base64.b64decode(value, validate=True) if value else None
        except ValueError:
            return None

    def set_layout(self, name, state):
        self.store.update({name: base64.b64encode(state).decode()})
