"""Evidence files inside a project: one validated record per file, sealed with its digest."""

import re
from pathlib import Path

from ..utils.engine_errors import EngineError
from ..utils.engine_helpers import atomic_write, digest, project_path, record_bytes, regular_input
from ..utils.host import private_directory, settled

LIMIT = 4 * 1024**2
NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,79}")


def sealed(record):
    """The bytes of a record behind its digest."""
    body = record_bytes(record, LIMIT)
    return b'{"sha256":"' + digest(body).encode() + b'","record":' + body + b"}\n"


def unsealed(kind, data):
    head, tail = b'{"sha256":"', b'","record":'
    if not data.startswith(head) or data[75:86] != tail or not data.endswith(b"}\n"):
        raise EngineError("asset")
    body = data[86:-2]
    if digest(body) != data[11:75].decode("ascii", "replace"):
        raise EngineError("asset", reason="digest_mismatch")
    try:
        return kind.model_validate_json(body)
    except ValueError as exc:
        raise EngineError("asset") from exc


class Records:
    """Named records of one type below `folder`. A damaged file is reported, never used."""

    def __init__(self, root: Path, folder: str, kind):
        self.root, self.folder, self.kind = root, folder, kind

    def path(self, name):
        if not NAME.fullmatch(name):
            raise EngineError("reference")
        return project_path(self.root, f"{self.folder}/{name}.json", file=True)

    def save(self, name, record):
        """Replace the whole file at once. A failed write leaves the previous record."""
        if type(record) is not self.kind:
            raise EngineError("validation")
        path = self.path(name)
        data = sealed(record)
        if len(data) > LIMIT:
            raise EngineError("configuration", reason="oversize")
        # The path is resolved, so the root must be too: a link or a short Windows name spells it differently.
        root = self.root.resolve()
        for parent in reversed([p for p in path.parents if p.is_relative_to(root) and p != root]):
            private_directory(parent, exist_ok=True)
        atomic_write(path, data)
        return record

    def load(self, name):
        with regular_input(self.path(name), limit=LIMIT) as (stream, _):
            return unsealed(self.kind, stream.read())

    def remove(self, name):
        settled(lambda: self.path(name).unlink(missing_ok=True))

    def names(self):
        folder = self.root / self.folder
        if not folder.is_dir() or folder.is_symlink():
            return []
        return sorted(p.stem for p in folder.glob("*.json") if NAME.fullmatch(p.stem))

    def all(self):
        """(records, names of damaged files)."""
        good, bad = {}, []
        for name in self.names():
            try:
                good[name] = self.load(name)
            except EngineError:
                bad.append(name)
        return good, bad
