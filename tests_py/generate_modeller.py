"""Runs in the worker environment with the real SPADRA Modeller and Profiler. Never part of the engine.

usage: generate_modeller.py make FOLDER | open FILE... | revise FILE
"""

import base64
import importlib.util
import json
import os
import sys
import zlib
from hashlib import sha256
from pathlib import Path

root = Path(os.environ["SPADRA_ROOT"])
spec = importlib.util.spec_from_file_location("applications.SPADRA", root / "__init__.py", submodule_search_locations=[str(root)])
sys.modules[spec.name] = package = importlib.util.module_from_spec(spec)
spec.loader.exec_module(package)

from applications.SPADRA.modeller import geom, interop, sgeo_io, xform  # noqa: E402
from applications.SPADRA.modeller.model import Model  # noqa: E402
from applications.SPADRA.modeller.session import Session  # noqa: E402
from applications.SPADRA.profiler import sdrw_io  # noqa: E402
from applications.SPADRA.profiler.model import Sketch  # noqa: E402
from applications.SPADRA.profiler.session import Session as Drawing  # noqa: E402
from src.utils.sgeo import SGEODocument  # noqa: E402

METRES = {"mm": 0.001, "cm": 0.01, "m": 1.0}


def make(folder):
    """One stand with everything that only the Modeller can read: see `holds` in the test."""
    sheet = Drawing(Sketch("Plate outline", unit="cm"))
    sheet.run("rectangle", {"p1": [0, 0], "p2": [30, 20]})
    sdrw_io.save(sheet, str(folder / "plate.sdrw"))
    sheet, _ = sdrw_io.open_file(str(folder / "plate.sdrw"))
    s = Session(Model("Stand", "mm"))

    def run(name, /, **args):
        return s.run(name, args)["result"]

    run("define_param", name="Gap", type="length", value=250)
    frame = run("new_object", name="Frame", position=[100, 200, 0], rotation=[0, 0, 30])["object"]
    base = run("create_primitive", kind="box", name="Base", parent=frame, args={"width": 800, "depth": 600, "height": 100})
    post = run("create_primitive", kind="box", name="Post", parent=frame, args={"width": 100, "depth": 100, "height": 900})
    run("set_transform", object=post["object"], position=[0, 0, 400])
    run("add_dimension", kind="axis_distance", a={"object": base["object"], "point": "max"},
        b={"object": post["object"], "point": "min"}, axis="z", value="Gap", move=post["object"])
    run("define_material", name="Oak", colour="#AA7744")
    run("set_object", object=base["object"], material="Oak")
    cutter = run("create_primitive", kind="cylinder", name="Hole", parent=frame, args={"radius": 50, "height": 400})
    run("add_void", cutter=cutter["body"], targets=[base["body"]])
    run("set_object", object=cutter["object"], visible=False)
    plate = run("create_from_profiler", name="Plate", depth=20, position=[0, 0, 1500],
                **interop.profile_from_sketch(sheet.sk, "mm"))
    run("add_modifier", body=plate["body"], kind="subdivision")
    sgeo_io.save(s, str(folder / "stand.sgeo"))
    document = SGEODocument.open(folder / "stand.sgeo", mode="read")
    ids = {(o.get("metadata") or {}).get("modeller:body"): o["id"] for o in document.as_dict()["objects"]}
    shapes = {}
    for body, result in s.state.bodies.items():
        matrix = xform.world(s.model.d["objects"], s.model.d["bodies"][body]["object"])
        points = geom.triangulate(result.mesh)["vertices"]
        shapes[ids[body]] = [[c * METRES["mm"] for c in xform.apply(matrix, p)] for p in points]
    (folder / "shapes.json").write_text(json.dumps(shapes))
    variants(folder, document)


def variants(folder, document):
    """The same file with its editable model harmed in the ways that a file can be."""
    blob = document.metadata[sgeo_io.KEY_MODEL]
    raw = zlib.decompress(base64.b64decode("".join(blob["chunks"])))

    def packed(data, **values):
        text = base64.b64encode(zlib.compress(data)).decode()
        return dict(blob, chunks=[text], bytes=len(data), sha256=sha256(data).hexdigest(), **values)

    bomb = bytes(61 << 20)
    cases = {
        "digest": dict(blob, sha256="0" * 64),
        "cut": dict(blob, chunks=[blob["chunks"][0][:-40]]),
        "text": dict(blob, chunks=["not base64!"]),
        "encoding": dict(blob, encoding="plain"),
        "shape": ["no", "record"],
        "bomb": packed(bomb),
        "nested": packed(b"[" * 200000),
        "newer": packed(raw, schema_version=2),
    }
    for name, value in cases.items():
        copy = document.copy(fresh_id=False)
        copy.set_metadata({sgeo_io.KEY_MODEL: value})
        copy.save(folder / f"{name}.sgeo")
    # What SEngine wrote before it protected these documents: a component on an object of the view.
    copy = document.copy(fresh_id=False)
    oid = next(o["id"] for o in copy.as_dict()["objects"] if o["name"] == "Post")
    known = copy.get(oid)["metadata"]
    copy.apply([{"op": "metadata", "id": oid, "value": {**known, "sengine:component": {"body": {"mass": 2.0}}}}])
    copy.save(folder / "before.sgeo")


def describe(path):
    """What the Modeller itself finds when it opens the file."""
    s, report = sgeo_io.open_file(str(path))
    d = s.model.d
    points = []
    for body, result in s.state.bodies.items():
        matrix = xform.world(d["objects"], d["bodies"][body]["object"])
        points += [[c * METRES[d["unit"]] for c in xform.apply(matrix, p)] for p in geom.triangulate(result.mesh)["vertices"]]
    return dict(kind=report["kind"], warnings=report["warnings"], skipped=report.get("skipped", []), digest=s.model.digest(),
                revision=d["revision"], document=d["id"], unit=d["unit"], points=points,
                objects={o["name"]: [o["id"], (o["meta"].get("profile_source") or {}).get("sketch_name")] for o in d["objects"].values()},
                counts={k: len(d[k]) for k in ("params", "dimensions", "voids", "modifiers", "materials")})


def revise(path):
    """An edit in the Modeller, saved over its own file."""
    s, _ = sgeo_io.open_file(str(path))
    s.run("set_param", {"key": "Gap", "value": 300})
    sgeo_io.save(s)


if __name__ == "__main__":
    action, *names = sys.argv[1:]
    if action == "make":
        make(Path(names[0]))
    elif action == "open":
        print(json.dumps([describe(n) for n in names]))
    else:
        revise(names[0])
