"""Append-only SGEO checkpoints. project.json is the sole commit point."""

from contextlib import contextmanager

from ..domain.contracts.asset import ArtifactRef
from ..domain.contracts.project import Handle, Manifest
from ..utils import host
from ..utils.engine_errors import EngineError
from ..utils.engine_helpers import (
    MAX_BYTES,
    atomic_write,
    canonical_bytes,
    digest,
    project_path,
)


@contextmanager
def locked(project):
    with host.locked_directory(project.root) as info:
        if not host.protected(project.root, info, private=False):
            raise EngineError("permission")
        yield project.validate()


def head(manifest, document):
    return max(
        (h for h in manifest.artifacts if h.reference.artifact_id == document),
        key=lambda h: h.reference.revision,
        default=None,
    )


def publish(project, previous, info, data):
    with locked(project) as current:
        if head(current, info.document) != previous or digest(data) != info.sha256:
            raise EngineError("conflict")
        if previous:
            project.resolve(previous)
            if info.revision != previous.reference.revision + 1:
                raise EngineError("conflict")
        h = Handle(
            project=current.project,
            revision=current.revision + 1,
            producer=project.run,
            size=len(data),
            reference=ArtifactRef(
                artifact_id=info.document, revision=info.revision, sha256=info.sha256
            ),
        )
        manifest = Manifest(
            version=1,
            project=current.project,
            revision=h.revision,
            artifacts=current.artifacts + (h,),
        )
        raw = canonical_bytes(manifest.model_dump(mode="json"))
        if len(raw) > MAX_BYTES:
            raise EngineError("storage")
        root = project_path(project.root, "objects", file=True)
        host.private_directory(root, exist_ok=True)
        target = project_path(project.root, "objects/" + info.sha256, file=True)
        atomic_write(target, data)
        project.validate()
        atomic_write(project.root / "project.json", raw)
        project.manifest = manifest
        return h


def save_as(project, handle, relative, expected):
    """Export a committed checkpoint. Never overwrite an unobserved version."""
    with locked(project) as manifest:
        if head(manifest, handle.reference.artifact_id) != handle:
            raise EngineError("conflict")
        data = project.resolve(handle)
        path = project_path(project.root, relative, file=True)
        if (
            path.suffix.lower() != ".sgeo"
            or path.relative_to(project.root).parts[0] == "objects"
        ):
            raise EngineError("permission")
        if path.exists():
            from ..utils.engine_helpers import regular_input

            with regular_input(path, limit=16 << 20) as (stream, stat):
                if (
                    stat.st_nlink != 1
                    or not host.owned(path, stat)
                    or digest(stream.read()) != expected
                ):
                    raise EngineError("conflict")
        elif expected is not None:
            raise EngineError("conflict")
        atomic_write(path, data)
        return digest(data)
