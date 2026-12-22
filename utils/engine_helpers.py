"""Bounded parsing, canonical JSON, verified file reads and strict atomic publication."""
from contextlib import contextmanager
import hashlib
import json
import math
import os
import re
from pathlib import Path, PureWindowsPath
import stat
import secrets

import yaml

from .engine_errors import EngineError, classify
from .host import settled

MAX_BYTES = 65536
MAX_DEPTH = 12
MAX_NODES = 4096
MAX_NUMBER = 256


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
                raise EngineError("permission", "resolve", reason="link")
            if path.exists() and (not file or position < len(win.parts) - 1) and not path.is_dir():
                raise EngineError("configuration", "resolve")
        path = path.resolve()
        if path == base or not path.is_relative_to(base):
            raise EngineError("configuration", "resolve")
        return path
    except OSError as exc:
        raise classify(exc, "resolve") from exc
    except (ValueError, RuntimeError) as exc:
        raise EngineError("configuration", "resolve") from exc


def _check(value, *, settings=True):
    """Bound traversal even for cycles or repeated subtrees supplied by callers."""
    remaining = MAX_NODES

    def visit(item, depth):
        nonlocal remaining
        remaining -= 1
        if depth > MAX_DEPTH or remaining < 0:
            raise EngineError("configuration", "parse", reason="complexity")
        kind = type(item)
        if kind is dict:
            for key, child in item.items():
                if type(key) is not str:
                    raise ValueError("Non-string key")
                key.encode("utf-8")
                visit(child, depth + 1)
        elif kind is list and not settings:
            for child in item:
                visit(child, depth + 1)
        elif kind is str:
            item.encode("utf-8")
        elif kind is float:
            if not math.isfinite(item):
                raise ValueError("Non-finite number")
        elif kind is int:
            if abs(item) >= 10 ** MAX_NUMBER:
                raise ValueError("Integer too large")
        elif kind is not bool and (settings or item is not None):
            raise ValueError("Unsupported value")

    visit(value, 1)


def canonical_bytes(data) -> bytes:
    """Encode the engine JSON subset without implicit key or tuple coercion."""
    _check(data, settings=False)
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def record_bytes(record, limit) -> bytes:
    """A validated record in the same canonical form. Its type bounds the shape, `limit` the bytes."""
    data = json.dumps(record.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if len(data) > limit:
        raise EngineError("configuration", reason="oversize")
    return data


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _mapping(pairs):
    result = {}
    for key, value in pairs:
        if type(key) is not str:
            raise ValueError("Non-string key")
        if key in result:
            raise EngineError("configuration", "parse", reason="duplicate")
        result[key] = value
    return result


def _at(reason, mark):
    return EngineError("configuration", "parse", reason=reason,
                       location=(mark.line + 1, mark.column + 1) if mark else None)


class _Loader(yaml.SafeLoader):
    depth = 0
    nodes = 0

    def compose_node(self, parent, index):
        event = self.peek_event()
        self.nodes += 1
        if self.depth >= MAX_DEPTH or self.nodes > 2 * MAX_NODES:
            raise _at("complexity", event.start_mark)
        if (getattr(event, "anchor", None) or getattr(event, "tag", None)
                or isinstance(event, yaml.AliasEvent)):
            raise _at("unsafe_yaml", event.start_mark)
        self.depth += 1
        try:
            return super().compose_node(parent, index)
        finally:
            self.depth -= 1

    def construct_mapping(self, node, deep=False):
        result = {}
        for key_node, value_node in node.value:
            if key_node.tag.endswith(":merge"):
                raise _at("unsafe_yaml", key_node.start_mark)
            key = self.construct_object(key_node, deep=True)
            if type(key) is not str:
                raise _at("value", key_node.start_mark)
            if key in result:
                raise _at("duplicate", key_node.start_mark)
            result[key] = self.construct_object(value_node, deep=True)
        return result

    def construct_scalar(self, node):
        if node.tag.endswith(":bool") and node.value not in ("true", "false"):
            raise _at("value", node.start_mark)
        if node.tag.endswith((":int", ":float")) and (
                len(node.value) > MAX_NUMBER or not re.fullmatch(
                    r"-?(?:0|[1-9][0-9]*)(?:[.][0-9]+)?(?:[eE][+-]?[0-9]+)?", node.value)):
            raise _at("value", node.start_mark)
        return super().construct_scalar(node)


def _json_number(token):
    if len(token) > MAX_NUMBER:
        raise ValueError("Numeric token too long")
    return float(token) if any(c in token for c in ".eE") else int(token)


def parse(raw: bytes, *, json_only=False, records=False) -> dict:
    if type(raw) is not bytes or type(json_only) is not bool:
        raise EngineError("configuration", "parse", reason="value")
    if len(raw) > MAX_BYTES:
        raise EngineError("configuration", "parse", reason="oversize")
    try:
        text = raw.decode("utf-8")
        if json_only:
            data = json.loads(text, object_pairs_hook=_mapping, parse_constant=_json_number,
                              parse_int=_json_number, parse_float=_json_number)
        else:
            data = yaml.load(text, Loader=_Loader)
        if type(data) is not dict:
            raise ValueError("Expected mapping")
        _check(data, settings=not (json_only and records))
        return data
    except json.JSONDecodeError as exc:
        raise EngineError("configuration", "parse", reason="syntax",
                          location=(exc.lineno, exc.colno)) from exc
    except yaml.YAMLError as exc:
        raise _at("syntax", getattr(exc, "problem_mark", None)) from exc
    except UnicodeError as exc:
        raise EngineError("configuration", "parse", reason="encoding") from exc
    except RecursionError as exc:
        raise EngineError("configuration", "parse", reason="complexity") from exc
    except (ValueError, TypeError, OverflowError) as exc:
        raise EngineError("configuration", "parse", reason="value") from exc


@contextmanager
def _parent(path, operation):
    """Pin each POSIX directory component and keep only the final descriptor."""
    if (not isinstance(path, Path) or not path.is_absolute() or not path.name
            or ".." in path.parts or "\x00" in str(path)):
        raise EngineError("configuration", operation)
    if os.name != "posix":
        if path.parent.resolve() != path.parent:
            raise EngineError("permission", operation, reason="link")
        yield None
        return
    flags = os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_PATH", os.O_RDONLY)
    fd = os.open(path.anchor, flags)
    try:
        for component in path.parent.parts[1:]:
            child = os.open(component, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _entry(path, parent):
    return path.name if parent is not None else path


def _version(info, *, handle=False):
    # On Windows a path reports creation time as st_ctime, but a handle reports change time.
    # Compare creation time across the two and change time between handle reads.
    changed = info.st_ctime_ns
    if os.name == "nt" and not handle:
        changed = getattr(info, "st_birthtime_ns", changed)
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, changed)


@contextmanager
def regular_input(path: Path, *, limit=MAX_BYTES):
    """Check the entry, open handle and final entry, including unlink and rename."""
    if type(limit) is not int or limit < 1:
        raise EngineError("configuration", "read")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        with _parent(path, "read") as parent:
            name = _entry(path, parent)
            before = os.stat(name, dir_fd=parent, follow_symlinks=False)
            if stat.S_ISLNK(before.st_mode):
                raise EngineError("permission", "read", reason="link")
            if not stat.S_ISREG(before.st_mode):
                raise EngineError("configuration", "read", reason="non_regular")
            if before.st_size > limit:
                raise EngineError("configuration", "read", reason="oversize")
            with settled(lambda: open(name, "rb", opener=lambda n, _: os.open(n, flags, dir_fd=parent))) as stream:
                opened = os.fstat(stream.fileno())
                if _version(before) != _version(opened) or not stat.S_ISREG(opened.st_mode):
                    raise EngineError("conflict", "read", reason="changed")
                yield stream, opened
                try:
                    final = path.lstat()
                except FileNotFoundError as exc:
                    raise EngineError("conflict", "read", reason="changed") from exc
                if (_version(os.fstat(stream.fileno()), handle=True) != _version(opened, handle=True)
                        or _version(final) != _version(opened)):
                    raise EngineError("conflict", "read", reason="changed")
    except OSError as exc:
        raise classify(exc, "read") from exc


def read_snapshot(path: Path) -> tuple[bytes, int]:
    with regular_input(path) as (stream, info):
        raw = stream.read(MAX_BYTES + 1)
        if len(raw) != info.st_size:
            raise EngineError("conflict", "read", reason="changed")
        return raw, info.st_mtime_ns


def read_bytes(path: Path) -> bytes:
    return read_snapshot(path)[0]


def verify_file(path: Path, *, size: int, sha256: str, limit: int) -> None:
    """Verify a declared file without materializing its contents in memory."""
    if (type(size) is not int or type(limit) is not int or not 0 < size <= limit
            or type(sha256) is not str or not re.fullmatch(r"[a-f0-9]{64}", sha256)):
        raise EngineError("reference", "validate")
    with regular_input(path, limit=limit) as (stream, info):
        if info.st_size != size:
            raise EngineError("asset", "read", reason="size_mismatch")
        remaining = size
        hasher = hashlib.sha256()
        while remaining:
            chunk = stream.read(min(1024**2, remaining))
            if not chunk:
                raise EngineError("conflict", "read", reason="changed")
            hasher.update(chunk)
            remaining -= len(chunk)
    if hasher.hexdigest() != sha256:
        raise EngineError("asset", "validate", reason="digest_mismatch")


def _check_destination(path, parent, protected):
    try:
        target = os.stat(_entry(path, parent), dir_fd=parent, follow_symlinks=False)
    except FileNotFoundError:
        target = None
    if target is not None and not stat.S_ISREG(target.st_mode):
        raise EngineError("permission", "write")
    for source in protected:
        if (path == source or path.resolve() == source.resolve()
                or (target is not None and os.path.samestat(target, source.stat()))):
            raise EngineError("conflict", "write", reason="protected")


def _publish(path, parent, data, protected):
    _check_destination(path, parent, protected)
    temp = _entry(path.with_name(".sengine-" + secrets.token_hex(16)), parent)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
    fd = os.open(temp, flags, 0o600, dir_fd=parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            if stream.write(data) != len(data):
                raise EngineError("storage", "write", reason="short_write")
            stream.flush()
            os.fsync(stream.fileno())
            staged = os.fstat(stream.fileno())
        _check_destination(path, parent, protected)
        current = os.stat(temp, dir_fd=parent, follow_symlinks=False)
        if (not os.path.samestat(staged, current) or current.st_size != len(data)
                or (parent is not None and not os.path.samestat(os.fstat(parent), path.parent.stat()))):
            raise EngineError("conflict", "write", reason="changed")
        settled(lambda: os.replace(temp, _entry(path, parent), src_dir_fd=parent, dst_dir_fd=parent))
    except BaseException as failure:
        # Cleanup must not hide an interruption, a full disk or a failed rename.
        try:
            os.unlink(temp, dir_fd=parent)
        except FileNotFoundError:
            pass
        except OSError as cleanup:
            failure.cleanup_error = cleanup
        raise


def atomic_write(path: Path, data: bytes, *, protected=()):
    """Strict replacement with POSIX directory sync and explicit post-commit failure."""
    if not isinstance(data, bytes):
        raise EngineError("configuration", "write")
    protected = tuple(protected)
    if any(not isinstance(p, Path) or not p.is_absolute() for p in protected):
        raise EngineError("configuration", "write")
    try:
        with _parent(path, "write") as parent:
            _publish(path, parent, data, protected)
            if parent is not None:
                try:
                    directory = os.open(".", os.O_DIRECTORY | os.O_RDONLY, dir_fd=parent)
                    try:
                        os.fsync(directory)
                    finally:
                        os.close(directory)
                except OSError as exc:
                    raise EngineError("storage", "write", reason="durability") from exc
    except OSError as exc:
        raise classify(exc, "write") from exc
