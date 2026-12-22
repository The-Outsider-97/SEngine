"""Private, bounded, regenerable derivatives. Never consulted for source identity."""

import re
from contextlib import contextmanager
from pathlib import Path

from ..utils import host
from ..utils.engine_errors import EngineError
from ..utils.engine_helpers import atomic_write, digest, read_bytes, regular_input
from .compiler import LIMIT, compile_asset, decode


@contextmanager
def directory(project):
    root = Path.cwd() / ("meshes-" + str(project))
    host.private_directory(root, exist_ok=True)
    with host.locked_directory(root, wait=True) as info:
        if not host.protected(root, info):
            raise EngineError("permission")
        yield root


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


def build(doc, info, segments, identity, project, reuse=None):
    data = compile_asset(doc, info, segments, identity, reuse)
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
