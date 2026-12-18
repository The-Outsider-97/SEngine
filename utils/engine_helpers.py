"""Bounded input and portable, project-relative paths for configuration."""
from contextlib import contextmanager
import hashlib
import json
import math
import os
import re
from pathlib import Path, PureWindowsPath
import stat

import yaml

from .engine_errors import EngineError, classify

MAX_BYTES = 65536
MAX_DEPTH = 12


def project_path(root: Path, value: str, *, file=False) -> Path:
    """Resolve portable paths below a trusted root, rejecting links for file inputs."""
    if not isinstance(value, str) or not isinstance(root, Path):
        raise EngineError("configuration", "resolve")
    win = PureWindowsPath(value)
    if (not root.is_absolute() or win.anchor or not win.parts or ".." in win.parts
            or any(part.endswith((" ", ".")) or PureWindowsPath(part).is_reserved()
                   or any(c in '<>:"|?*' or ord(c) < 32 for c in part) for part in win.parts)):
        raise EngineError("configuration", "resolve")
    try:
        base = root.resolve()
        path = base
        for position, part in enumerate(win.parts):
            path = path / part
            if file and (path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())):
                raise EngineError("permission", "resolve")
            if path.exists() and (not file or position < len(win.parts) - 1) and not path.is_dir():
                raise EngineError("configuration", "resolve")
        path = path.resolve()
        if path == base or not path.is_relative_to(base):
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
        for key, item in value.items():
            key.encode("utf-8")
            _check(item, depth + 1)
    elif type(value) not in (str, int, float, bool):
        raise ValueError("Unsupported setting")
    elif isinstance(value, str):
        value.encode("utf-8")
    elif isinstance(value, float) and not math.isfinite(value):
        _reject(value)


@contextmanager
def regular_input(path: Path, *, limit=MAX_BYTES):
    """Check the file actually opened, including replacement during a read."""
    if (not isinstance(path, Path) or not path.is_absolute()
            or type(limit) is not int or limit < 1):
        raise EngineError("configuration", "resolve")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        before = path.lstat()
        if stat.S_ISLNK(before.st_mode):
            raise EngineError("permission", "read")
        if not stat.S_ISREG(before.st_mode) or before.st_size > limit:
            raise EngineError("configuration", "read")
        with open(path, "rb", opener=lambda name, _: os.open(name, flags)) as stream:
            opened = os.fstat(stream.fileno())
            if not os.path.samestat(before, opened) or not stat.S_ISREG(opened.st_mode):
                raise EngineError("conflict", "read")
            if opened.st_size > limit:
                raise EngineError("configuration", "read")
            yield stream, opened
            after = os.fstat(stream.fileno())
            if (not os.path.samestat(after, path.lstat()) or after.st_size != opened.st_size
                    or after.st_mtime_ns != opened.st_mtime_ns or after.st_ctime_ns != opened.st_ctime_ns):
                raise EngineError("conflict", "read")
    except OSError as exc:
        raise classify(exc, "read") from exc


def read_snapshot(path: Path) -> tuple[bytes, int]:
    with regular_input(path) as (stream, info):
        raw = stream.read(MAX_BYTES + 1)
        if len(raw) != info.st_size:
            raise EngineError("conflict", "read")
        return raw, info.st_mtime_ns


def read_bytes(path: Path) -> bytes:
    return read_snapshot(path)[0]


def parse(raw, *, json_only=False):
    if not isinstance(raw, bytes) or len(raw) > MAX_BYTES:
        raise EngineError("configuration", "parse")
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


def atomic_write(path: Path, data: bytes, *, protected=()):
    """Same-directory replacement only. Never truncate the destination on failure."""
    from tempfile import NamedTemporaryFile

    if not isinstance(path, Path) or not path.is_absolute() or not isinstance(data, bytes):
        raise EngineError("configuration", "write")
    temp = None
    try:
        try:
            if path.is_symlink() or (path.exists() and not path.is_file()):
                raise EngineError("permission", "write")
            for source in protected:
                if path.resolve() == source.resolve() or (path.exists() and path.samefile(source)):
                    raise EngineError("conflict", "write")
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
