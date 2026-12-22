"""One open revision per context. No caller-supplied paths on the wire."""

from pathlib import Path
from uuid import uuid4

from ..domain.contracts.project import Handle, Manifest
from ..utils.engine_errors import EngineError
from ..utils.host import private_directory
from ..utils.engine_helpers import (
    atomic_write,
    canonical_bytes,
    digest,
    parse,
    project_path,
    read_bytes,
    regular_input,
)


def manifest_at(root):
    data = parse(
        read_bytes(project_path(root, "project.json", file=True)),
        json_only=True,
        records=True,
    )
    if type(data.get("version")) is not int or data["version"] != 1:
        raise EngineError("version")
    try:
        return Manifest.model_validate_json(canonical_bytes(data))
    except ValueError as exc:
        raise EngineError("project") from exc


class Project:
    def __init__(self, root: Path):
        if not root.is_absolute() or root.is_symlink() or not root.is_dir():
            raise EngineError("project")
        self.root = root.resolve()
        self.manifest = manifest_at(self.root)
        self.run = uuid4()
        self.closed = False

    @classmethod
    def create(cls, root: Path):
        if not root.is_absolute() or root.exists():
            raise EngineError("project")
        private_directory(root)
        try:
            manifest = Manifest(version=1, project=uuid4(), revision=1, artifacts=())
            atomic_write(root / "sengine.yaml", b"schema_version: 1\n")
            atomic_write(
                root / "project.json", canonical_bytes(manifest.model_dump(mode="json"))
            )
            return cls(root)
        except BaseException:
            for name in ("project.json", "sengine.yaml"):
                (root / name).unlink(missing_ok=True)
            root.rmdir()
            raise

    def validate(self):
        if self.closed or self.manifest != manifest_at(self.root):
            raise EngineError("conflict")
        return self.manifest

    def refresh(self):
        """Read the revision again, before the first use, when a predecessor may have published."""
        manifest = manifest_at(self.root)
        if self.closed or manifest.project != self.manifest.project:
            raise EngineError("conflict")
        self.manifest = manifest

    def resolve(self, handle: Handle) -> bytes:
        if handle not in self.validate().artifacts:
            raise EngineError("permission")
        path = project_path(self.root, "objects/" + handle.reference.sha256, file=True)
        with regular_input(path, limit=max(1, handle.size)) as (stream, info):
            if info.st_nlink != 1 or info.st_size != handle.size:
                raise EngineError("reference")
            data = stream.read(handle.size + 1)
        if len(data) != handle.size or digest(data) != handle.reference.sha256:
            raise EngineError("asset")
        return data

    def close(self):
        self.closed = True
