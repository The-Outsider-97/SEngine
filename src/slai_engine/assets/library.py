"""SGEO files that ship with the engine, checked against their index before use."""

import json
from pathlib import Path

from ..utils.engine_errors import EngineError
from ..utils.engine_helpers import digest

ROOT = Path(__file__).resolve().parents[1] / "library"
TEST_CELL = (
    "environments/test_cell.sgeo", "rigs/robot_arm.sgeo", "geometry/base.sgeo",
    "geometry/crate.sgeo", "environments/ground.sgeo",
)


def names():
    return tuple(json.loads((ROOT / "index.json").read_text(encoding="utf-8")))


def read(name):
    index = json.loads((ROOT / "index.json").read_text(encoding="utf-8"))
    if name not in index:
        raise EngineError("asset")
    data = (ROOT / name).read_bytes()
    if len(data) != index[name]["size"]:
        raise EngineError("asset", reason="size_mismatch")
    if digest(data) != index[name]["sha256"]:
        raise EngineError("asset", reason="digest_mismatch")
    return data


def template(kind):
    """Project files {relative path: bytes}. The first one is the document to open."""
    if kind == "test-cell":
        return {f"assets/{name}": read(name) for name in TEST_CELL}
    if kind == "empty":
        return {"assets/scene.sgeo": read("templates/empty.sgeo")}
    raise EngineError("validation")
