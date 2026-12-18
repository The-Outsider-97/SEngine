"""Verify engine model files as opaque bytes. Never import or execute a model."""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re

from .engine_errors import EngineError
from .engine_helpers import parse, project_path, read_bytes, regular_input

MAX_MODELS = 128
MAX_TOTAL_BYTES = 8 * 1024**3
_CHUNK = 1024**2


@dataclass(frozen=True)
class ModelFile:
    name: str
    path: Path
    size: int
    sha256: str


def load_manifest(path: Path) -> tuple[ModelFile, ...]:
    """Validate all declarations before opening any payloads."""
    if not isinstance(path, Path) or not path.is_absolute() or path.suffix.lower() != ".json":
        raise EngineError("reference", "resolve")
    doc = parse(read_bytes(path), json_only=True)
    entries = doc.get("models")
    version = doc.get("schema_version")
    if (doc.keys() != {"schema_version", "models"} or type(version) is not int or version != 1
            or not isinstance(entries, dict) or not 1 <= len(entries) <= MAX_MODELS):
        raise EngineError("reference", "parse")
    seen = {str(path.resolve()).casefold()}
    total = 0
    models = []
    for name, item in sorted(entries.items()):
        if (not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", name)
                or not isinstance(item, dict) or item.keys() != {"path", "size", "sha256"}):
            raise EngineError("reference", "parse")
        size, fingerprint = item["size"], item["sha256"]
        if (type(size) is not int or size < 1 or not isinstance(fingerprint, str)
                or not re.fullmatch(r"[0-9a-f]{64}", fingerprint)):
            raise EngineError("reference", "parse")
        total += size
        target = project_path(path.parent, item["path"], file=True)
        key = str(target).casefold()
        if total > MAX_TOTAL_BYTES or key in seen:
            raise EngineError("reference", "resolve")
        seen.add(key)
        models.append(ModelFile(name, target, size, fingerprint))
    return tuple(models)


def verify_models(manifest: Path) -> tuple[ModelFile, ...]:
    """Stream each declared file once. A failed set never yields partial results."""
    models = load_manifest(manifest)
    for model in models:
        with regular_input(model.path, limit=MAX_TOTAL_BYTES) as (stream, info):
            if info.st_size != model.size:
                raise EngineError("asset", "read")
            remaining = model.size
            hasher = hashlib.sha256()
            while remaining:
                chunk = stream.read(min(_CHUNK, remaining))
                if not chunk:
                    raise EngineError("conflict", "read")
                hasher.update(chunk)
                remaining -= len(chunk)
            if hasher.hexdigest() != model.sha256:
                raise EngineError("asset", "validate")
    return models
