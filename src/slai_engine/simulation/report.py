"""Evidence of one recorded physics run: what ran, what was measured and how to check it."""

import csv
import io
import json
from dataclasses import asdict
from importlib.metadata import version

import numpy as np

from ..utils.engine_errors import EngineError
from ..utils.engine_helpers import atomic_write
from .tasks import ENGINE

LIMIT = 256 << 20  # bytes of one file


def columns(run, names):
    """Names of the measured values of a tick."""
    out = ["tick", "time_s", "contacts", "depth_m", "kinetic_J", "potential_J", "largest_contact_force_N"]
    for i, part in enumerate(run.parts):
        out += [f"{names[i]} {axis}_m" for axis in "xyz"]
    for i in run.joints:
        unit = "rad" if run.parts[i].kind == "hinge" else "m"
        out += [f"{names[i]} joint_{unit}", f"{names[i]} joint_{unit}/s", f"{names[i]} effort_{'N m' if unit == 'rad' else 'N'}"]
    return out


def row(run, tick):
    s = run.stats[tick]
    found = run.touching(tick)
    force = None if found is None else max((float(np.linalg.norm(f)) for _, f, _, _ in found), default=0.0)
    out = [tick, run.time(tick), s.contacts, s.depth, s.kinetic, s.potential, force]
    out += [float(v) for v in run.frames[tick][:, :3, 3].flat]
    for i in run.joints:
        out += run.joint(tick, run.parts[i].object)
    return out


def labels(run):
    """Readable, different names for the simulated parts."""
    known, out = {o.id: o.name for o in run.asset.info.objects}, []
    for part in run.parts:
        name, n = known[part.object] or "object", 2
        while name in out:
            name, n = f"{known[part.object] or 'object'} {n}", n + 1
        out.append(name)
    return out


def manifest(run):
    """Everything that decides the run, and its fingerprint. The same inputs on the same build give it again."""
    info = run.asset.info
    return dict(
        format=1, kind="simulation-run", document=str(info.document), document_sha256=info.sha256,
        settings=run.settings.model_dump(), sengine=version("sengine"), engine=ENGINE, ticks=run.tick,
        finished=run.finished, trajectory_sha256=run.digest(), missed_events=run.missed,
        contact_points_recorded=run.recorded, peaks={**asdict(run.peak), "contact_force": run.hardest})


def save(run, path):
    """Write a finished or paused run. `.csv` holds the table, `.json` also the manifest and the events."""
    names, ticks = labels(run), range(run.tick + 1)
    head = columns(run, names)
    if path.suffix.lower() == ".csv":
        text = io.StringIO(newline="")
        out = csv.writer(text, lineterminator="\n")
        out.writerow(head)
        out.writerows(row(run, t) for t in ticks)
        data = text.getvalue().encode()
    else:
        named = {p.object: n for p, n in zip(run.parts, names)}
        data = json.dumps(dict(
            manifest(run), parts=[dict(name=n, object=str(p.object), shape=p.shape) for n, p in zip(names, run.parts)],
            events=[dict(tick=t, kind=k, a=named[a], b=named[b]) for t, k, a, b in run.events],
            columns=head, rows=[row(run, t) for t in ticks]), allow_nan=False).encode()
    if len(data) > LIMIT:
        raise EngineError("configuration", reason="oversize")
    atomic_write(path, data)
    return path
