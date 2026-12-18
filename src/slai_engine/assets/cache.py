"""Private, bounded, regenerable derivatives. Never consulted for source identity."""

import os
import re
from contextlib import contextmanager
from pathlib import Path

from ..utils.engine_errors import EngineError
from ..utils.engine_helpers import atomic_write, digest, read_bytes, regular_input
from .compiler import LIMIT, compile_asset, decode


@contextmanager
def directory(project):
    import fcntl

    root = Path.cwd() / ("meshes-" + str(project))
    root.mkdir(mode=0o700, exist_ok=True)
    fd = os.open(root, os.O_NOFOLLOW | os.O_DIRECTORY | os.O_RDONLY)
    try:
        stat = os.fstat(fd)
        if stat.st_uid != os.getuid() or stat.st_mode & 0o077:
            raise EngineError("permission")
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield root
    finally:
        os.close(fd)


def lookup(info, identity, project):
    with directory(project) as root:
        entry = root / identity
        try:
            with regular_input(entry, limit=LIMIT) as (stream, _):
                data = stream.read(LIMIT + 1)
            if read_bytes(entry.with_suffix(".sha256")) == digest(data).encode():
                decode(data, info, identity)
                return data
        except (EngineError, OSError, ValueError, KeyError, TypeError):
            return None


def build(doc, info, segments, identity, project):
    data = compile_asset(doc, info, segments, identity)
    decode(data, info, identity)
    with directory(project) as root:
        entry = root / identity
        entries = []
        total = len(data)
        for path in root.iterdir():
            if path != entry and re.fullmatch("[0-9a-f]{64}", path.name):
                stat = path.lstat()
                total += stat.st_size
                entries.append((stat.st_mtime_ns, path, stat.st_size))
        for i, (_, path, size) in enumerate(sorted(entries)):
            if total <= 256 << 20 and len(entries) - i < 64:
                break
            path.unlink()
            path.with_suffix(".sha256").unlink(missing_ok=True)
            total -= size
        atomic_write(entry, data)
        atomic_write(entry.with_suffix(".sha256"), digest(data).encode())
    return data
