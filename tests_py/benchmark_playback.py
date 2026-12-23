"""Speed of a run with physical joints in the real window, on a private copy of the models.

    python benchmark_playback.py MODEL.sgeo [MODEL.sgeo ...]

Needs SLAI_ROOT and SLAI_WORKER_PYTHON, like the tests with a window. The result is one JSON line per model.
"""

import json
import sys
import tempfile
import time
from pathlib import Path

from test_editor import Window


def measure(path, base, seconds=4.0, rounds=3):
    w = Window(base)
    try:
        s, name = w.session, f"assets/{Path(path).name}"
        began = time.perf_counter()
        s.create_project(Path(base) / "Project", {name: Path(path).read_bytes()})
        w.until(lambda: s.asset is not None, 600)
        w.until(lambda: not s.queue, 600)
        out = {"model": Path(path).name, "objects": len(s.info.objects), "open": round(time.perf_counter() - began, 2)}
        w.shell.set_workspace("simulation")
        s.configure_run(scenario="articulated", duration=seconds)
        pictures = []
        w.view.frameSwapped.connect(lambda: pictures.append(time.perf_counter()))
        out["speed"], out["pictures"] = [], []
        for _ in range(rounds):
            w.trigger("run")
            if any(level == "error" for level, _ in w.notes):
                raise RuntimeError(w.notes[-1][1])
            w.until(lambda: s.run is not None and s.run_tick >= 20, 300)
            pictures.clear()
            start, first = time.perf_counter(), s.run_tick
            w.until(lambda: s.playing is None, 120)
            taken = time.perf_counter() - start
            out["speed"].append(round((s.run_tick - first) * s.run.settings.dt / taken, 3))
            out["pictures"].append(round(len(pictures) / taken, 1))
            w.trigger("reset")
        out["errors"] = [t for level, t in w.notes if level == "error"] + w.faults
        return out
    finally:
        w.close()


if __name__ == "__main__":
    for model in sys.argv[1:]:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            print(json.dumps(measure(model, folder)), flush=True)
