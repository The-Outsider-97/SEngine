"""Append-only SGEO checkpoints. project.json is the sole commit point."""

import os
from contextlib import contextmanager

from ..domain.contracts.asset import ArtifactRef
from ..domain.contracts.project import Handle, Manifest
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
    import fcntl

    fd = os.open(project.root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        stat = os.fstat(fd)
        if stat.st_uid != os.getuid() or stat.st_mode & 0o022:
            raise EngineError("permission")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise EngineError("conflict") from exc
        yield project.validate()
    finally:
        os.close(fd)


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
        root.mkdir(mode=0o700, exist_ok=True)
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
                    or stat.st_uid != os.getuid()
                    or digest(stream.read()) != expected
                ):
                    raise EngineError("conflict")
        elif expected is not None:
            raise EngineError("conflict")
        atomic_write(path, data)
        return digest(data)
