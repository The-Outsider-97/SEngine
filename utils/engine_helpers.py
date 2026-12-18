"""Bounded input and portable, project-relative paths for configuration."""
import hashlib
import json
import math
import re
from pathlib import Path, PureWindowsPath
import stat

import yaml

from .engine_errors import EngineError, classify

MAX_BYTES = 65536
MAX_DEPTH = 12


def project_path(root: Path, value: str) -> Path:
    win = PureWindowsPath(value)
    if (not root.is_absolute() or win.anchor or not win.parts or ".." in win.parts
            or any(part.endswith((" ", ".")) or PureWindowsPath(part).is_reserved()
                   or any(c in '<>:"|?*' or ord(c) < 32 for c in part) for part in win.parts)):
        raise EngineError("configuration", "resolve")
    try:
        base = root.resolve()
        path = base.joinpath(*win.parts).resolve()
        if path == base or not path.is_relative_to(base) or (path.exists() and not path.is_dir()):
            raise EngineError("configuration", "resolve")
        return path
    except (ValueError, RuntimeError, OSError) as exc:
        raise EngineError("configuration", "resolve") from exc


def canonical_bytes(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def _mapping(pairs):
    result = {}
    for key, value in pairs:
        if type(key) is not str or key in result:
            raise ValueError("Invalid or repeated key")
        result[key] = value
    return result


class _Loader(yaml.SafeLoader):
    depth = 0

    def compose_node(self, parent, index):
        event = self.peek_event()
        if (self.depth >= MAX_DEPTH or getattr(event, "anchor", None)
                or getattr(event, "tag", None) or isinstance(event, yaml.AliasEvent)):
            raise ValueError("Invalid YAML structure")
        self.depth += 1
        try:
            return super().compose_node(parent, index)
        finally:
            self.depth -= 1

    def construct_mapping(self, node, deep=False):
        return _mapping((self.construct_object(k, deep=True), self.construct_object(v, deep=True))
                        for k, v in node.value)

    def construct_scalar(self, node):
        if node.tag.endswith(":bool") and node.value not in ("true", "false"):
            raise ValueError("Use literal true or false")
        if node.tag.endswith((":int", ":float")) and not re.fullmatch(
                r"-?(?:0|[1-9][0-9]*)(?:[.][0-9]+)?(?:[eE][+-]?[0-9]+)?", node.value):
            raise ValueError("Use decimal numbers")
        return super().construct_scalar(node)


def _reject(value):
    raise ValueError("Non-finite number")


def _check(value, depth=1):
    if depth > MAX_DEPTH:
        raise ValueError("Too deep")
    if isinstance(value, dict):
        for item in value.values():
            _check(item, depth + 1)
    elif type(value) not in (str, int, float, bool):
        raise ValueError("Unsupported setting")
    elif isinstance(value, str):
        value.encode("utf-8")
    elif isinstance(value, float) and not math.isfinite(value):
        _reject(value)


def read_bytes(path):
    try:
        if not stat.S_ISREG(path.stat().st_mode):
            raise EngineError("configuration", "read")
        with path.open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
    except OSError as exc:
        raise classify(exc, "read") from exc
    if len(raw) > MAX_BYTES:
        raise EngineError("configuration", "read")
    return raw


def parse(raw, *, json_only=False):
    try:
        text = raw.decode("utf-8")
        data = (json.loads(text, object_pairs_hook=_mapping, parse_constant=_reject)
                if json_only else yaml.load(text, Loader=_Loader))
        if not isinstance(data, dict):
            raise ValueError("Expected mapping")
        _check(data)
        return data
    except (ValueError, TypeError, RecursionError, OverflowError, yaml.YAMLError) as exc:
        raise EngineError("configuration", "parse") from exc


def atomic_write(path: Path, data: bytes):
    """Same-directory replacement only. Never truncate the destination on failure."""
    import os
    from tempfile import NamedTemporaryFile

    if not path.is_absolute():
        raise EngineError("configuration", "write")
    temp = None
    try:
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temp = Path(stream.name)
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, path)
            temp = None
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
    except OSError as exc:
        raise classify(exc, "write") from exc
