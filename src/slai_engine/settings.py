"""Phase-02 entry point. Validate each layer before accepting the next."""
from contextlib import contextmanager
from datetime import date
import os
from pathlib import Path
import platform
import sys
from typing import Literal
from uuid import UUID, uuid5

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .domain.contracts.asset import ArtifactRef
from .utils.config_loader import load_global_config
from .utils.engine_errors import EngineError, diagnostic_source
from .utils.engine_helpers import canonical_bytes, digest, project_path


class Contract(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", allow_inf_nan=False)


class Engine(Contract):
    units: Literal["m", "cm", "mm"]
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"]
    asset_root: str
    cache_root: str
    recovery_root: str


class Rendering(Contract):
    """Only opengl is installed. bgfx is recognised to refuse it by name."""

    backend: Literal["opengl", "bgfx"]


class Physics(Contract):
    """Only mujoco is installed. jolt is recognised to refuse it by name."""

    backend: Literal["mujoco", "jolt"]


class Simulation(Contract):
    """The range that the native world accepts for one step."""

    step_seconds: float = Field(ge=0.0001, le=0.05)


class Training(Contract):
    enabled: bool
    lanes: int = Field(ge=1, le=48)  # parallel native worlds that one job may use on this host


class Security(Contract):
    max_workers: int = Field(ge=1, le=64)  # SLAI worker processes of one SEngine process
    timeout_seconds: float = Field(gt=0, le=3600)
    start_seconds: float = Field(gt=0, le=3600)  # a cold start loads PyTorch, slow when memory is short


class Lock(Contract):
    schema_version: int = Field(ge=1, le=1)
    repository: Literal["https://github.com/The-Outsider-97/SLAI"]
    branch: Literal["SLAI-v.2.5"]
    commit: Literal["ffc6e109d6c00e6747fe8d3c179e266a44be3d82"]
    verified_on: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    native_sgeo_format: Literal["0.3.0"]
    python_requires: Literal[">=3.10,<3.13"]


class Settings(Contract):
    engine: Engine
    rendering: Rendering
    physics: Physics
    simulation: Simulation
    training: Training
    security: Security
    lock: Lock
    assets: Path
    cache: Path
    recovery: Path

    def receipt(self):
        # A named snapshot of the effective configuration, excluding machine paths.
        payload = self.model_dump(exclude={"assets", "cache", "recovery"})
        ref = ArtifactRef(artifact_id=uuid5(UUID("13089a87-adbd-4950-8786-936d69db46c4"),
                                           "sengine/effective-settings"),
                          revision=1, sha256=digest(canonical_bytes(payload)))
        return {"ok": True, "schema_version": 1, "artifact": ref.model_dump(mode="json"),
                "warnings": ["This checks settings only. sengine health tests the installed runtime."]}


SECTIONS = {
    key: field.annotation for key, field in Settings.model_fields.items()
    if field.annotation in (Engine, Rendering, Physics, Simulation, Training, Security)
}


def _document(path):
    data = load_global_config(path)
    del data["__config_path__"]
    return data


def _layer(current, data, *, project=False):
    version = data.pop("schema_version", None)
    if type(version) is not int or version != 1:
        raise EngineError("configuration")
    for key, values in data.items():
        if key not in SECTIONS or not isinstance(values, dict):
            raise EngineError("configuration")
        if project and (key not in {"engine", "simulation"} or
                        (key == "engine" and values.keys() - {"units", "asset_root"})):
            raise EngineError("permission", reason="project_policy")
        if key == "training" and "workers" in values:
            raise EngineError("configuration", reason="retired_workers", fields=("workers",))
        current[key] = SECTIONS[key].model_validate({**current[key].model_dump(), **values})


def _validate(current, root, home, lock):
    engine = current["engine"]
    paths = [project_path(root, engine.asset_root), project_path(home, engine.cache_root),
             project_path(home, engine.recovery_root)]
    for i, path in enumerate(paths):
        if any(path.is_relative_to(other) or other.is_relative_to(path) for other in paths[:i]):
            raise EngineError("configuration", "resolve", reason="overlap")
    return Settings(**current, lock=lock, assets=paths[0], cache=paths[1], recovery=paths[2])


@contextmanager
def _settings_layer(source):
    with diagnostic_source(source):
        try:
            yield
        except ValidationError as exc:
            fields = (key for issue in exc.errors(include_input=False, include_context=False)
                      for key in issue["loc"])
            raise EngineError("configuration", reason="schema", fields=fields) from exc
        except (ValueError, OverflowError) as exc:
            raise EngineError("configuration", reason="value") from exc


def load_settings(*, user=None, project=None, environ=None, log_level=None, step_seconds=None):
    if (platform.system() not in {"Linux", "Windows", "Darwin"} or
            not (3, 10) <= sys.version_info[:2] < (3, 13)):
        raise EngineError("version")
    env = os.environ if environ is None else environ
    home = Path.home() / ".sengine"
    if not home.is_absolute() or (home.exists() and not home.is_dir()):
        raise EngineError("configuration", "resolve")
    root = home
    if project is not None:
        root = Path(project)
        if not root.is_absolute() or not root.is_dir():
            raise EngineError("project")
    with diagnostic_source("lock"):
        try:
            lock = Lock.model_validate(_document("slai.lock.json"))
            date.fromisoformat(lock.verified_on)
        except ValueError as exc:
            raise EngineError("version") from exc
    with _settings_layer("defaults"):
        current = {}
        for key, model in SECTIONS.items():
            doc = _document(key + ".yaml")
            if (doc.keys() != {"schema_version", key} or type(doc["schema_version"]) is not int
                    or doc["schema_version"] != 1):
                raise EngineError("configuration", reason="schema", fields=(key,))
            current[key] = model.model_validate(doc[key])
        result = _validate(current, root, home, lock)
    if user is not None:
        with _settings_layer("user"):
            _layer(current, _document(user))
            result = _validate(current, root, home, lock)
    if project is not None:
        with _settings_layer("project"):
            config = root / "sengine.yaml"
            if config.is_symlink() or not config.resolve().is_relative_to(root.resolve()):
                raise EngineError("permission", "resolve", reason="link")
            _layer(current, _document(config), project=True)
            result = _validate(current, root, home, lock)
    if any(k.startswith("SENGINE_") and k not in {"SENGINE_LOG_LEVEL", "SENGINE_STEP_SECONDS"}
           for k in env):
        raise EngineError("configuration", source="environment", reason="schema")
    for source, level, step in [
        ("environment", env.get("SENGINE_LOG_LEVEL"), env.get("SENGINE_STEP_SECONDS")),
        ("cli", log_level, step_seconds),
    ]:
        if level is None and step is None:
            continue
        with _settings_layer(source):
            if level is not None:
                current["engine"] = Engine.model_validate({**current["engine"].model_dump(), "log_level": level})
            if step is not None:
                if type(step) not in (int, float, str):
                    raise EngineError("configuration", reason="value", fields=("step_seconds",))
                current["simulation"] = Simulation(step_seconds=float(step))
            result = _validate(current, root, home, lock)
    for name, installed in (("physics", "mujoco"), ("rendering", "opengl")):
        if getattr(result, name).backend != installed:
            raise EngineError("capability", reason=name + "_backend", fields=(name, "backend"))
    return result
